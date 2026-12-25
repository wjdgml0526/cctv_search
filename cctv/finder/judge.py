"""장면 사진 판단(judge): 장면 하나의 사진들을 판단 LLM에 한 번 보내 질문에 답을 받는다.

- 계획 LLM과 따로 부른다. 계획 대화에는 답(예/아니오/모름과 짧은 이유)만 돌아간다.
- 부르기 전에 장부에 최대 비용을 잡는다. 한도에 걸리면 그 뒤 장면은 보내지 않고 멈춘다(남은 수를 알린다).
- 답은 LangGraph 체크포인트 밖 저장소(Answers, SQLite)에 바로 적는다. 이어 하기로 도구 마디가 처음부터
  다시 돌아도, 같은 질문·같은 사진·같은 모델이면 저장한 답을 쓰고 다시 보내지 않는다.
  답을 적은 뒤 장부를 정산한다. 그 사이에 죽으면 장부에는 잡아 둔 금액이 남지만(과대) 두 번 보내지는 않는다.
- 판단 모델은 둘 중 하나다. LlamaJudge(로컬 Qwen3.6, llama-server, 돈이 들지 않는다)와 OpenAIJudge(terra).
  사진은 둘 다 순간마다 낱장(photos.plan_singles)이다. 로컬 판단은 묶음 동안 GPU 잠금을 잡고 서버를 띄운다.
"""

import hashlib
import json
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from cctv.finder.cost import Ledger, OverBudget
from cctv.finder.photos import Photo, Scene

MODEL = "gpt-6.1-terra"
LOCAL_MODEL = "qwen3.6-35b-a3b-iq4xs"  # 장부·답 저장소에 적는 이름(config/prices.toml에 0원으로 있다)
LOCAL_MAX_OUTPUT = 256
MAX_OUTPUT = 1500  # 판단 하나의 최대 출력(추론 포함)
WORKERS = 4
ANSWERS = ("yes", "no", "unsure")

SYSTEM = """너는 CCTV 사진을 보고 질문에 답하는 판단자다.
- 한 장면의 프레임을 한 장씩 시간 순서로 준다. 사진 한 장이 한 순간이고, 각 사진의 영상 안 시각은 질문 글에
  사진 순서대로 적혀 있다.
- 빨간 테두리가 있으면 그 안이 볼 대상이다. 잘라 확대한 사진이면 가운데가 대상이다.
- 사진에서 보이는 것만으로 답한다. 질문의 행동이나 대상이 보이면 yes, 보이는 프레임들로 그것이 아니라고 판단할
  수 있으면 no다. unsure는 판단에 꼭 필요한 부분(손, 물건 등)이 가려지거나 프레임 사이에 빠져 정말 알 수 없을 때만
  쓰고, reason에 무엇이 가려졌거나 빠졌는지 적는다.
- reason은 무엇을 보고 그렇게 판단했는지 한국어 한두 문장으로 쓴다.
- at_ms는 가장 잘 보이는 프레임의 시각(영상 안 ms)을 알면 적고, 모르면 null이다."""

JSON_NOTE = '\n\n답은 JSON 한 줄로만 쓴다: {"answer": "yes" | "no" | "unsure", "reason": "...", "at_ms": 숫자 또는 null}'

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": list(ANSWERS)},
                   "reason": {"type": "string"},
                   "at_ms": {"type": ["number", "null"]}},
    "required": ["answer", "reason", "at_ms"],
    "additionalProperties": False,
}


def _times_note(photos: list[Photo]) -> str:
    ms = [round(s.ms) for p in photos for s in p.shots]
    return f"프레임들의 영상 안 시각(ms, 사진 순서대로): {ms}"


class OpenAIJudge:
    """terra를 Responses API로 부른다. 자동 재시도는 끈다(다시 보낼 때마다 장부에 적어야 해서)."""

    def __init__(self, model: str = MODEL, effort: str = "low", max_output: int = MAX_OUTPUT, timeout: float = 120,
                 client=None):
        from openai import OpenAI

        self.client = client or OpenAI(timeout=timeout, max_retries=0)
        self.model, self.effort, self.max_output = model, effort, max_output

    def __call__(self, question: str, photos: list[Photo]) -> tuple[dict, object]:
        import base64

        content = [{"type": "input_text", "text": f"질문: {question}\n{_times_note(photos)}"}]
        for p in photos:
            b64 = base64.b64encode(Path(p.path).read_bytes()).decode()
            content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"})
        r = self.client.responses.create(
            model=self.model, instructions=SYSTEM, input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_schema", "name": "judgment", "schema": SCHEMA, "strict": True}},
            reasoning={"effort": self.effort}, max_output_tokens=self.max_output, store=False,
        )
        return json.loads(r.output_text), r.usage


def parse_json(text: str) -> dict:
    """글에서 첫 JSON 객체를 꺼낸다. 없으면 빈 dict(_clean이 형식 오류로 처리한다)."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return json.loads(m[0]) if m else {}
    except json.JSONDecodeError:
        return {}


class LlamaJudge:
    """로컬 Qwen3.6을 llama-server(OpenAI 호환 /v1/chat/completions)로 부른다. 돈은 들지 않는다.
    server: judge_server.LlamaServer 또는 ExternalServer. session() 안에서만 부른다(Judge.run이 연다)."""

    local = True

    def __init__(self, server, model: str = LOCAL_MODEL, max_tokens: int = LOCAL_MAX_OUTPUT, timeout: float = 300):
        self.server, self.model, self.max_tokens, self.timeout = server, model, max_tokens, timeout

    def session(self):
        return self.server.session()

    def __call__(self, question: str, photos: list[Photo]) -> tuple[dict, dict]:
        import base64
        import urllib.request

        content: list = []
        for p in photos:
            b64 = base64.b64encode(Path(p.path).read_bytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text": f"질문: {question}\n{_times_note(photos)}"})
        body = {"messages": [{"role": "system", "content": SYSTEM + JSON_NOTE}, {"role": "user", "content": content}],
                "temperature": 0, "max_tokens": self.max_tokens, "chat_template_kwargs": {"enable_thinking": False},
                # 형식을 문법으로 강제한다(reason을 먼저 쓰게 했을 때 30%가 JSON 대신 글로 답했다, 2026-12-25 MEVA)
                "response_format": {"type": "json_schema", "json_schema": {"name": "judgment", "schema": SCHEMA}}}
        req = urllib.request.Request(self.server.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.loads(r.read())
        u = out.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0),
                 "input_tokens_details": {"cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)}}
        return parse_json(out["choices"][0]["message"].get("content") or ""), usage


class Answers:
    """판단 답 저장소. key = 모델·질문·사진 경로(사진 이름에 장면·시각·박스가 들어 있다)."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, isolation_level=None, check_same_thread=False, timeout=30)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("""CREATE TABLE IF NOT EXISTS answers (
            key TEXT PRIMARY KEY, search_id TEXT, scene_id TEXT, question TEXT, model TEXT,
            answer TEXT, reason TEXT, at_ms REAL, call_id INTEGER, at TEXT DEFAULT CURRENT_TIMESTAMP)""")
        self._lock = threading.Lock()

    @staticmethod
    def key(model: str, question: str, photos: list[Photo]) -> str:
        # 판단자 지시문을 고치면 예전 답을 다시 쓰지 않는다
        return hashlib.sha1(json.dumps([model, SYSTEM, question, [p.path for p in photos]]).encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        with self._lock:
            r = self.con.execute("SELECT answer, reason, at_ms FROM answers WHERE key = ?", (key,)).fetchone()
        return None if r is None else {"answer": r[0], "reason": r[1], "at_ms": r[2]}

    def put(self, key: str, search_id: str, scene_id: str, question: str, model: str, ans: dict,
            call_id: int | None) -> None:
        with self._lock:
            self.con.execute("INSERT OR REPLACE INTO answers (key, search_id, scene_id, question, model, answer, "
                             "reason, at_ms, call_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                             (key, search_id, scene_id, question, model, ans["answer"], ans["reason"],
                              ans.get("at_ms"), call_id))

    def close(self) -> None:
        self.con.close()


@dataclass
class Verdict:
    scene_id: str
    answer: str  # yes / no / unsure / error
    reason: str
    at_ms: float | None = None
    cached: bool = False


@dataclass
class JudgeRun:
    verdicts: list[Verdict] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # 한도에 걸려 보내지 않은 장면
    budget_hit: bool = False


def _refused_before_billing(e: Exception) -> bool:
    import openai

    return isinstance(e, openai.BadRequestError | openai.AuthenticationError | openai.PermissionDeniedError
                      | openai.NotFoundError | openai.RateLimitError)


def _clean(ans: dict) -> dict:
    a = str(ans.get("answer", "")).lower()
    if a not in ANSWERS:
        raise ValueError(f"판단 답 형식이 틀렸다: {ans}")
    at = ans.get("at_ms")
    return {"answer": a, "reason": str(ans.get("reason", ""))[:500],
            "at_ms": float(at) if isinstance(at, int | float) else None}


class Judge:
    """model, max_output, workers, refused를 주지 않으면 판단 모델에 맞춘다(로컬: 한 번에 하나, 실패는 청구 없음)."""

    def __init__(self, search_id: str, model_fn: Callable, ledger: Ledger, answers: Answers, model: str | None = None,
                 max_output: int | None = None, workers: int | None = None,
                 refused: Callable[[Exception], bool] | None = None):
        self.local = bool(getattr(model_fn, "local", False))
        self.id, self.fn, self.ledger, self.answers = search_id, model_fn, ledger, answers
        self.model = model or getattr(model_fn, "model", None) or (LOCAL_MODEL if self.local else MODEL)
        self.max_output = max_output or (getattr(model_fn, "max_tokens", None) if self.local else None) or MAX_OUTPUT
        self.workers = workers or (1 if self.local else WORKERS)
        self.refused = refused or ((lambda e: True) if self.local else _refused_before_billing)

    def estimate(self, question: str, photos: list[Photo]) -> int:
        """입력 토큰 어림(넉넉히): 사진 토큰 + 글자 하나를 토큰 하나로 + 틀 여유."""
        return sum(p.tokens for p in photos) + len(SYSTEM) + len(question) + len(_times_note(photos)) + 300

    def one(self, scene: Scene, photos: list[Photo], question: str) -> Verdict:
        """한 장면. 한도에 걸리면 OverBudget을 그대로 낸다."""
        key = Answers.key(self.model, question, photos)
        old = self.answers.get(key)
        if old is not None:
            return Verdict(scene.id, old["answer"], old["reason"], old["at_ms"], cached=True)
        cid = self.ledger.reserve(self.id, "judge", self.model, self.estimate(question, photos), self.max_output,
                                  photos=len(photos))
        try:
            raw, usage = self.fn(question, photos)
            ans = _clean(raw)
        except Exception as e:  # noqa: BLE001  장면 하나의 실패로 나머지를 멈추지 않는다
            self.ledger.fail(cid, repr(e), charged=not self.refused(e))
            return Verdict(scene.id, "error", f"{type(e).__name__}: {e}"[:300])
        self.answers.put(key, self.id, scene.id, question, self.model, ans, cid)
        self.ledger.settle(cid, usage, result=json.dumps(ans, ensure_ascii=False))
        return Verdict(scene.id, ans["answer"], ans["reason"], ans["at_ms"])

    def run(self, items: list[tuple[Scene, list[Photo]]], question: str) -> JudgeRun:
        """장면들을 나란히 판단한다. 한도에 걸린 뒤의 장면은 보내지 않는다. 결과는 items 순서."""
        out = JudgeRun()
        stop = threading.Event()
        results: dict[int, Verdict] = {}

        def work(i: int, scene: Scene, photos: list[Photo]) -> None:
            if stop.is_set() and self.answers.get(Answers.key(self.model, question, photos)) is None:
                return
            try:
                results[i] = self.one(scene, photos, question)
            except OverBudget:
                stop.set()

        new = any(self.answers.get(Answers.key(self.model, question, ps)) is None for _, ps in items)
        session = getattr(self.fn, "session", None)
        t0 = time.time()
        with session() if (new and session) else nullcontext(), ThreadPoolExecutor(self.workers) as ex:
            for f in [ex.submit(work, i, sc, ps) for i, (sc, ps) in enumerate(items)]:
                f.result()
        if new and self.local:
            self.ledger.add_gpu(self.id, "judge", time.time() - t0, note=f"{self.model} {len(items)}장면")
        for i, (sc, _) in enumerate(items):
            if i in results:
                out.verdicts.append(results[i])
            else:
                out.skipped.append(sc.id)
        out.budget_hit = stop.is_set()
        return out
