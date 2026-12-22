"""장면 사진 판단(judge): 장면 하나의 사진들을 판단 LLM에 한 번 보내 질문에 답을 받는다.

- 계획 LLM과 따로 부른다. 계획 대화에는 답(예/아니오/모름과 짧은 이유)만 돌아간다.
- 부르기 전에 장부에 최대 비용을 잡는다. 한도에 걸리면 그 뒤 장면은 보내지 않고 멈춘다(남은 수를 알린다).
- 답은 LangGraph 체크포인트 밖 저장소(Answers, SQLite)에 바로 적는다. 이어 하기로 도구 마디가 처음부터
  다시 돌아도, 같은 질문·같은 사진·같은 모델이면 저장한 답을 쓰고 다시 보내지 않는다.
  답을 적은 뒤 장부를 정산한다. 그 사이에 죽으면 장부에는 잡아 둔 금액이 남지만(과대) 두 번 보내지는 않는다.
"""

import hashlib
import json
import sqlite3
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from cctv.finder.cost import Ledger, OverBudget
from cctv.finder.photos import Photo, Scene

MODEL = "gpt-6.1-terra"
MAX_OUTPUT = 1500  # 판단 하나의 최대 출력(추론 포함)
WORKERS = 4
ANSWERS = ("yes", "no", "unsure")

SYSTEM = """너는 CCTV 사진을 보고 질문에 답하는 판단자다.
- 사진 한 장에 여러 칸이 있고, 칸 위에 그 순간의 시각이 적혀 있다. 칸은 시간 순서다.
- 빨간 테두리가 있으면 그 안이 볼 대상이다. 잘라 확대한 사진이면 가운데가 대상이다.
- 사진에서 보이는 것만으로 답한다. 질문의 행동이나 대상이 보이면 yes, 보이는 칸들로 그것이 아니라고 판단할 수
  있으면 no다. unsure는 판단에 꼭 필요한 부분(손, 물건 등)이 가려지거나 칸 사이에 빠져 정말 알 수 없을 때만
  쓰고, reason에 무엇이 가려졌거나 빠졌는지 적는다.
- reason은 무엇을 보고 그렇게 판단했는지 한국어 한두 문장으로 쓴다.
- at_ms는 가장 잘 보이는 칸의 시각(영상 안 ms)을 알면 적고, 모르면 null이다."""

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
    return f"칸들의 영상 안 시각(ms): {ms}"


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
    def __init__(self, search_id: str, model_fn: Callable, ledger: Ledger, answers: Answers, model: str = MODEL,
                 max_output: int = MAX_OUTPUT, workers: int = WORKERS,
                 refused: Callable[[Exception], bool] = _refused_before_billing):
        self.id, self.fn, self.ledger, self.answers, self.model = search_id, model_fn, ledger, answers, model
        self.max_output, self.workers, self.refused = max_output, workers, refused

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

        with ThreadPoolExecutor(self.workers) as ex:
            for f in [ex.submit(work, i, sc, ps) for i, (sc, ps) in enumerate(items)]:
                f.result()
        for i, (sc, _) in enumerate(items):
            if i in results:
                out.verdicts.append(results[i])
            else:
                out.skipped.append(sc.id)
        out.budget_hit = stop.is_set()
        return out
