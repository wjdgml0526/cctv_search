"""새 검색의 계획 루프(LangGraph): 계획 → 도구 → 계획 … → 끝.

마디는 셋이다. plan이 계획 LLM을 한 번 부르고, tools가 그 답의 도구 호출을 실행하고, ask가 사람에게 묻는다.
도구 호출이 없거나 finish를 부르면 끝난다. 방법·도구·순서는 LLM이 정하고, 코드는 다음만 강제한다.
- 비용: 부르기 전에 장부(cost.Ledger)에 최대 비용을 잡는다(계획 호출도, 판단 호출도). 한도에 걸리면 ask가
  "장면 N개 확인, M개 남음. 더 찾아볼까요?"라고 묻는다(금액은 사람에게 보이지 않는다). 더 찾으면 한도를
  RAISE_KRW 올리고, 그만이면 마무리 몫(cost.FINISH_KRW)으로 계획 LLM이 finish를 부르게 한다.
- 단계 수: MAX_STEPS번 계획하면 멈춘다(status=steps).
- run_code(sandbox.py)는 격리된 곳에서 돈다. GPU를 쓰고 1800초를 넘을 수 있으면 먼저 묻는다. GPU 시간은 장부에 적는다.
- 묻기는 LangGraph interrupt다. run()이 질문을 돌려주고, 답을 주고 run()을 다시 부르면 이어 간다.
- 이어 하기: LangGraph 체크포인트(SqliteSaver)가 마디가 끝날 때마다 대화와 장면을 저장한다. 프로세스가 죽으면
  끝난 마디는 다시 하지 않고, 하던 마디를 처음부터 한다. 그때 답을 못 받은 계획 호출은 장부가 잡아 둔 금액으로
  확정한다(recover). 돈이 드는 판단(4단계)은 장부와 별도 저장으로 같은 사진을 두 번 보내지 않게 한다.

비용 예약에 쓸 입력 토큰은 직전 호출의 실제 입력 + 그 뒤에 더한 글자 수(글자 하나를 토큰 하나로, 넉넉히)
+ 더한 사진의 토큰 어림이다. 첫 호출은 지시문·도구 정의·요청의 글자 수다.
"""

import base64
import json
import sqlite3
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime
from itertools import pairwise
from operator import add
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from cctv.finder.cost import Ledger, OverBudget
from cctv.finder.coverage import (
    GAP_DEFAULT,
    NO_SAMPLE_NOTE,
    coverage,
    no_sample,
    sample_gaps,
    scope_scene_ids,
)
from cctv.finder.gpu import gpu_lock
from cctv.finder.judge import Judge
from cctv.finder.photos import Scene
from cctv.finder.sandbox import ASK_OVER_S, Sandbox
from cctv.finder.tools import (
    MAX_CODE_SCENES,
    MAX_JUDGE,
    MAX_SHOTS,
    TOOLS,
    Workspace,
    scene_rows,
)

MODEL = "gpt-6.1-terra"
MAX_STEPS = 40
MAX_OUTPUT = 4000  # 계획 호출 하나의 최대 출력(추론 포함)
OUT_DIR = Path("outputs/finder")
RAISE_KRW = 1000  # 사람이 더 찾기를 허락할 때마다 올리는 한도
MAX_FINAL_CALLS = 2  # 그만하기로 한 뒤 마무리 계획 호출 수

SYSTEM = """너는 CCTV 영상에서 사용자가 말한 장면을 찾는 검색 계획자다. 도구를 골라 쓰고, 결과를 보고 계획을 고친다.

원칙
- 같은 결과라면 싸게 찾는다. 하지만 못 찾았으면 한도 안에서 아직 쓰지 않은 방법(다른 도구, 다른 묶음, 범위
  넓히기)을 더 써 본다. 한도에 닿으면 사람에게 더 쓸지 묻는 것은 시스템이 한다.
  돈이 드는 일(사진을 보는 것) 앞에는 왜 필요한지와 대략의 양을 한 줄로 적는다.
- 처음에 overview를 한 번 부르고, 요청이 '하나 찾기'인지 '끝까지 확인'인지 판단해 근거와 함께 적는다.
  - one(하나 찾기): 하나만 찾으면 되는 요청. 예: "~하는 장면 하나 찾아줘", "그 사람이 언제 들어왔어?"
  - all(끝까지 확인): 있는지 없는지 확인, 몇 번인지 세기, 모두 찾기처럼 '없다'까지 말해야 하는 요청.
    예: "~한 적 있는지 찾아줘", "훔쳤는지 확인해줘". 한 번만 일어났다는 보장이 없으면 all이다.
  - 애매하면 all로 한다.
- 구역 이름은 모델이 붙인 것이라 틀릴 수 있다. 위치가 중요하면 look으로 화면을 보고 확인한다.
- rank 점수는 순서를 정하는 단서일 뿐이다. 점수가 높아도 정답이 아닐 수 있고, 낮아도 정답일 수 있다.
- 손동작(물건을 집기·넣기, 손 뻗기)은 rank(CLIP 문구 유사도)로 잘 잡히지 않는다. 먼저 look으로 대상 위치(예:
  진열장)를 화면 좌표로 확인하고, 준비된 자세(overview의 ready에 pose, 전처리가 0.5초 간격으로 훑어 둔 것)를
  쓴다. 자세가 없거나 덜 훑은 영상, 더 촘촘해야 하는 구간만 scan_pose로 훑는다. 그다음 run_code에서 pose_features(hand_in, wrist_to_hip 등)로
  손목이 그 위치에 닿은 순간이나 사람 수 같은 조건으로 장면을 좁힌 뒤 judge한다. 구역 이름에 찾는 물건이 없으면 look으로 위치부터 본다.
  자세로 장면을 만들 때는 link로 사람별 줄을 잇고 spans(pad_ms 1000~2000)로 조건이 참인 순간 앞뒤만 장면으로 하고,
  그 사람의 상자(spans의 box)를 장면 box로 넣는다(to_scenes). 고정 길이 칸(예: 20초마다)으로 자르지 않는다.
  손동작은 1초 안팎이라 judge의 step_ms를 500 이하로, mode는 crop(대상만 크게, 손이 잘 보인다)으로 먼저 본다. 장면이 길면 칸 간격이 벌어져 동작이 칸 사이에 빠진다.
- judge 질문은 무엇이 보이면 yes인지 구체적으로 쓴다. '불분명하면 unsure' 같은 말은 넣지 않는다(판단자가 이미
  안다). 모름이 많으면 같은 방법으로 더 보지 말고 step_ms를 줄이거나 crop으로 크게 보거나 질문을 바꾸고,
  그럴듯한 모름 장면은 show로 사람에게 보여 준다.
- 장면은 번호(id)로 가리킨다. 도구 결과에 없는 번호를 지어내지 않는다.
- 처음에 set_mode로 one(하나 찾으면 끝) 또는 all(빠짐없이 확인)을 정한다. 사용자가 바꾸면 따른다.
JUDGE_TERRA
  one이면 그럴듯한 후보가 나오는 대로 show로 보여 준다. 사람이 '찾았다'고 확인하면 검색이 끝난다.
- 못 찾았다(not_found)거나 여기서 멈추겠다(stopped)고 finish하면, 시스템이 먼저 사용자에게 더 찾을지 묻는다.
  사용자가 더 찾기를 고르면 아직 쓰지 않은 방법으로 이어 간다. 사용자가 그만하기로 하면 그때 finish로 정리한다.
- rank와 judge로 풀기 어려운 조건(시간 순서, 위치, 머문 시간, 사람 수 세기 등)은 run_code로 전처리 결과를
  계산해 장면 묶음을 만든다. 돈은 들지 않지만 GPU 작업은 오래 걸릴 수 있으니 필요한 만큼만 쓴다.
- all이면 먼저 run_code로 영상 전체에서 조건에 맞는 장면을 빠짐없이 뽑고(준비된 자세가 없는 영상만 scan_pose로 먼저 훑는다),
  set_scope로 '다 봤다'의 기준(범위, 훑기 방식, 그 묶음, 빈 구간 표본 수)을 정한다. rank 묶음은 유사도 상위
  일부라 기준이 될 수 없다. 묶음을 judge로 다 보고, 모름은 다시 보거나 show하고, sample_gaps 표본을 judge로 본다.
  coverage로 남은 조건을 확인한다. 기준을 못 채우면 finish(candidates/not_found)는 거절된다.
  결과는 '없었다'가 아니라 '이 범위에서 이 방법으로는 찾지 못했다'로 쓴다.
- 사람이 확인하기 전에는 찾았다고 단정하지 않는다. finish의 summary에는 본 범위와 보지 않은 것을 함께 적는다.
- 사용자에게 보이는 글은 한국어로 쓴다."""


WIDE_GAP_MS = 1000.0  # judge 칸 간격이 이보다 넓으면 짧은 동작이 빠질 수 있다고 알린다


def _max_gap(ps: list) -> float:
    """장면 사진들의 칸 시각 사이 가장 넓은 간격(ms)."""
    ms = sorted(sh.ms for p in ps for sh in p.shots)
    return max((b - a for a, b in pairwise(ms)), default=0.0)


def _merge(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    scenes: Annotated[dict, _merge]  # 장면 번호 → Scene.to_dict()
    sets: Annotated[dict, _merge]  # 묶음 이름 → 장면 번호들(순서대로)
    steps: int
    status: str  # "" 진행 중 / done / answered / stopped / steps
    result: dict
    last_input: int  # 직전 계획 호출의 실제 입력 토큰
    added_tokens: Annotated[int, add]  # 그 뒤에 더한 사진 토큰(어림)
    added_chars: Annotated[int, add]  # 그 뒤에 더한 글자 수
    verdicts: Annotated[dict, _merge]  # 장면 번호 → {question, answer, reason, at_ms}(마지막 판단)
    shown: Annotated[dict, _merge]  # 사람에게 보여 준 장면 번호 → 메모
    partial: Annotated[dict, _merge]  # 일부만 담은 묶음 이름 → 이유(끝까지 확인의 범위로 못 쓴다)
    mode: str  # one / all / ""(아직)
    pending: dict | None  # {"kind": "budget"}: ask가 물을 것
    replies: Annotated[dict, _merge]  # ask 도구 호출 id → 사람의 답
    asks: int  # 비용을 물은 횟수(한도 올리기를 두 번 적지 않는 열쇠)
    finishing: bool  # 사람이 그만하기로 했다
    scope: dict | None  # 끝까지 확인의 범위와 기준(set_scope)
    confirmed: Annotated[dict, _merge]  # 사람이 "이 장면이 맞다"고 한 장면 번호
    final_calls: int
    no_sample: list  # 끝까지 확인을 끝낼 때 사람에게 보여 준 no 표본(로컬 판단일 때)


def make_planner(model: str = MODEL, effort: str = "medium", max_output: int = MAX_OUTPUT):
    """terra는 추론과 도구를 Responses API에서 함께 쓴다. OpenAI 쪽에 저장하지 않고, 자동 재시도는 끈다
    (다시 보낼 때마다 장부에 적어야 해서)."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model, use_responses_api=True, store=False, include=["reasoning.encrypted_content"],
        reasoning={"effort": effort}, max_tokens=max_output, timeout=180, max_retries=0,
    ).bind_tools(TOOLS)


def usage_from(msg: AIMessage) -> dict:
    """LangChain usage_metadata → 장부의 usage 형식."""
    u = msg.usage_metadata or {}
    inp, out = u.get("input_token_details") or {}, u.get("output_token_details") or {}
    return {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
            "input_tokens_details": {"cached_tokens": inp.get("cache_read", 0) or 0,
                                     "cache_write_tokens": inp.get("cache_creation", 0) or 0},
            "output_tokens_details": {"reasoning_tokens": out.get("reasoning", 0) or 0}}


def _chars(msgs: list) -> int:
    n = 0
    for m in msgs:
        c = m.content
        if isinstance(c, str):
            n += len(c)
        else:
            n += sum(len(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") != "image_url")
        for tc in getattr(m, "tool_calls", None) or []:
            n += len(json.dumps(tc.get("args", {}), ensure_ascii=False))
    return n


MODE_NAMES = {"one": "하나 찾기(one)", "all": "끝까지 확인(all)"}
JUDGE_NOTES = {
    False: "- judge는 돈이 든다(판단 모델 terra). 점수 순 위쪽부터 조금씩(예: 10~20장면) 보고, 결과를 보고 다음을 정한다.",
    True: "- judge는 로컬 판단 모델(Qwen3.6)이 본다. 돈은 들지 않지만 장면 하나에 1~2초 걸리고 그동안 GPU를 쓴다. "
          "점수 순 위쪽부터 묶음으로(예: 20~40장면) 보고, 결과를 보고 다음을 정한다.\n"
          "  이 판단 모델은 모름(unsure)을 거의 쓰지 않는다. no도 틀릴 수 있다.",
}


def system_prompt(judge_local: bool = False) -> str:
    return SYSTEM.replace("JUDGE_TERRA", JUDGE_NOTES[judge_local])


def first_messages(prompt: str, limit_krw: int, mode: str = "", judge_local: bool = False) -> list:
    text = f"요청: {prompt}\n비용 한도: {limit_krw}원(넘으면 사람에게 더 쓸지 묻는다)."
    if mode in MODE_NAMES:
        text += f"\n사용자가 검색 방식을 {MODE_NAMES[mode]}로 정했다. set_mode로 바꾸지 않는다."
    return [SystemMessage(system_prompt(judge_local)), HumanMessage(text)]


def _refused_before_billing(e: Exception) -> bool:
    """보내기 전에 거절돼 청구되지 않았다고 볼 수 있는 오류(잘못된 요청, 인증, 요청 수 제한)."""
    import openai

    return isinstance(e, openai.BadRequestError | openai.AuthenticationError | openai.PermissionDeniedError
                      | openai.NotFoundError | openai.RateLimitError)


class Loop:
    def __init__(self, search_id: str, chat, ledger: Ledger, ws: Workspace, model: str = MODEL,
                 out_dir: Path = OUT_DIR, max_steps: int = MAX_STEPS, max_output: int = MAX_OUTPUT,
                 refused: Callable[[Exception], bool] = _refused_before_billing, judge: Judge | None = None,
                 sandbox: Sandbox | None = None, inbox: Callable[[], dict | None] | None = None):
        self.id, self.chat, self.ledger, self.ws, self.model = search_id, chat, ledger, ws, model
        self.judge = judge
        self.sandbox = sandbox
        self.inbox = inbox  # 검색 중에 사람이 보낸 것: {"mode": one/all, "confirmed": [장면 번호]}
        self.dir = out_dir / search_id
        self.max_steps, self.max_output, self.refused = max_steps, max_output, refused

    # --- 기록 ---

    def trace(self, kind: str, **data) -> None:
        """사람이 읽는 기록(이어 하면 같은 마디가 두 번 적힐 수 있다). 체크포인트가 기준이다."""
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / "trace.jsonl", "a") as f:
            f.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), "kind": kind, **data},
                               ensure_ascii=False, default=str) + "\n")

    # --- 마디 ---

    def plan(self, s: State) -> dict:
        if s.get("steps", 0) >= self.max_steps:
            self.trace("stop", reason="steps")
            return {"status": "steps", "result": self.fallback(s, "steps")}
        final = bool(s.get("finishing"))
        if final and s.get("final_calls", 0) >= MAX_FINAL_CALLS:
            return {"status": "stopped", "result": self.fallback(s, "stopped")}
        notes, upd = self._read_inbox(s)
        if upd.get("confirmed") and upd.get("mode", s.get("mode")) == "one":
            # 하나 찾기는 사람이 "찾았다"면 끝난다(계획 LLM을 다시 부르지 않는다)
            view = {**s, **upd, "confirmed": {**s.get("confirmed", {}), **upd["confirmed"]}}
            r = self.fallback(view, "candidates") | {"summary": "사람이 찾는 장면을 확인했다."}
            self.trace("stop", reason="confirmed", scenes=list(upd["confirmed"]))
            return {**upd, "status": "done", "result": r}
        msgs = s["messages"] + notes
        if s.get("last_input"):
            est = s["last_input"] + s.get("added_chars", 0) + s.get("added_tokens", 0) + _chars(notes)
        else:
            est = _chars(msgs) + len(json.dumps(TOOLS, ensure_ascii=False)) + s.get("added_tokens", 0)
        try:
            cid = self.ledger.reserve(self.id, "plan", self.model, est, self.max_output, final=final)
        except OverBudget as e:
            self.trace("stop", reason="budget", need_krw=e.need_krw, left_krw=e.left_krw, final=final)
            if final:  # 마무리 몫도 모자라다: 계획 LLM 없이 지금까지로 끝낸다
                return {"status": "stopped", "result": self.fallback(s, "stopped")}
            return {"pending": {"kind": "budget"}}  # 받은 메모는 이어 할 때 다시 읽는다(같은 내용이면 같은 결과)
        try:
            ai = self.chat.invoke(msgs)
        except Exception as e:
            self.ledger.fail(cid, repr(e), charged=not self.refused(e))
            self.trace("plan_error", error=repr(e))
            raise
        u = usage_from(ai)
        krw = self.ledger.settle(cid, u, result="tool_calls" if ai.tool_calls else "text")
        self.trace("plan", step=s.get("steps", 0) + 1, text=ai.text, tool_calls=ai.tool_calls,
                   input_tokens=u["input_tokens"], cached=u["input_tokens_details"]["cached_tokens"],
                   output_tokens=u["output_tokens"], krw=krw, final=final)
        return {**upd, "messages": [*notes, ai], "steps": s.get("steps", 0) + 1, "last_input": u["input_tokens"],
                "added_tokens": -s.get("added_tokens", 0), "added_chars": -s.get("added_chars", 0),
                "final_calls": s.get("final_calls", 0) + final}

    def _read_inbox(self, s: State) -> tuple[list, dict]:
        """사람이 검색 중에 보낸 방식 바꾸기와 "이 장면이 맞다". 이미 반영한 것은 다시 넣지 않는다."""
        box = (self.inbox() if self.inbox else None) or {}
        notes, upd = [], {}
        m = box.get("mode")
        if m in MODE_NAMES and m != s.get("mode"):
            notes.append(HumanMessage(f"사용자가 검색 방식을 {MODE_NAMES[m]}로 바꿨다."))
            upd["mode"] = m
        known = s.get("scenes", {})
        new = [i for i in box.get("confirmed", []) if i in known and i not in s.get("confirmed", {})]
        if new:
            upd["confirmed"] = dict.fromkeys(new, True)
            notes.append(HumanMessage(f"사용자가 장면 {', '.join(new)}이(가) 찾는 장면이 맞다고 확인했다."))
        return notes, upd

    def tools(self, s: State) -> dict:
        ai: AIMessage = s["messages"][-1]
        out: dict[str, Any] = {"messages": [], "scenes": {}, "sets": {}, "verdicts": {}, "shown": {}, "partial": {}}
        images: list = []
        for tc in ai.tool_calls:
            name, args = tc["name"], tc.get("args", {})
            try:
                content, extra = self._run(name, args, tc["id"], s, out, images)
            except Exception as e:  # noqa: BLE001  도구 오류는 LLM에게 알려 고치게 한다
                content, extra = {"error": f"{type(e).__name__}: {e}"}, {}
            out |= extra
            text = json.dumps(content, ensure_ascii=False)
            out["messages"].append(ToolMessage(text, tool_call_id=tc["id"], name=name))
            self.trace("tool", name=name, args=args, result=content)
        tokens = 0
        if images:
            parts: list = [{"type": "text", "text": "look 사진(시각은 칸 위에 적혀 있다):"}]
            for p in images:
                b64 = base64.b64encode(Path(p.path).read_bytes()).decode()
                parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                tokens += p.tokens
            out["messages"].append(HumanMessage(parts))
        out["added_tokens"] = tokens
        out["added_chars"] = _chars(out["messages"])
        return out

    def _known(self, s: State, out: dict) -> dict:
        return {**s.get("scenes", {}), **out["scenes"]}

    def _run(self, name: str, args: dict, call_id: str, s: State, out: dict, images: list) -> tuple[dict, dict]:
        if name == "overview":
            return self.ws.overview(), {}
        if name == "look":
            res, ps = self.ws.look(args["video"], args["at_ms"], args.get("mode", "frame"), args.get("box"))
            images.extend(ps)
            return res, {}
        if name == "rank":
            scenes, missing = self.ws.rank(args["phrase"], args["kind"], args.get("order"), args.get("videos"))
            set_name = args.get("name") or f"rank{len(s.get('sets', {})) + len(out['sets']) + 1}"
            out["scenes"] |= {sc.id: sc.to_dict() for sc in scenes}
            out["sets"] |= {set_name: [sc.id for sc in scenes]}
            out["partial"] |= {set_name: f"rank: 유사도 상위 {len(scenes)}개만 담았다"}
            res = {"set": set_name, "count": len(scenes), "top": scene_rows(scenes)}
            if missing:
                res["no_clip_index"] = missing
            return res, {}
        if name == "judge":
            return self._judge(args, s, out), {}
        if name == "run_code":
            return self._run_code(args, call_id, s, out), {}
        if name == "show":
            known = self._known(s, out)
            ids = [i for i in args.get("scene_ids", []) if i in known]
            out["shown"] |= dict.fromkeys(ids, args.get("note", ""))
            return {"shown": len(ids), "unknown_ids": [i for i in args.get("scene_ids", []) if i not in known]}, {}
        if name == "ask":
            return {"answer": s.get("replies", {}).get(call_id, "")}, {}
        if name == "set_mode":
            if args["mode"] not in ("one", "all"):
                raise ValueError(f"없는 방식: {args['mode']}")
            return {"mode": args["mode"]}, {"mode": args["mode"]}
        if name == "scan_pose":
            if self._needs_ok(tc_of(name, args)) and s.get("replies", {}).get(call_id) != "ok":
                return {"error": "사람이 이 긴 GPU 작업을 허락하지 않았다. 구간을 줄이거나 다른 방법을 쓴다."}, {}
            res, gpu_s = self.ws.scan_pose(args, timeout_s=max(600.0, 3 * self.ws.pose_estimate_s(args)))
            if gpu_s:
                self.ledger.add_gpu(self.id, "scan_pose", gpu_s, note=json.dumps(args, ensure_ascii=False)[:200])
            return res, {}
        if name == "set_scope":
            vids = args.get("videos") or self.ws.videos
            for v in vids:
                self.ws._check(v)
            sets = {**s.get("sets", {}), **out["sets"]}
            partial = {**s.get("partial", {}), **out["partial"]}
            names = list(args.get("sets") or [])
            if not names:
                raise ValueError("빠짐없이 판단할 묶음이 하나 이상 필요하다. run_code로 영상 전체에서 조건에 맞는 장면을 "
                                 "빠짐없이 뽑아 묶음을 만든다.")
            if bad := [n for n in names if n not in sets]:
                raise ValueError(f"없는 묶음: {bad} (있는 것: {sorted(sets)})")
            if bad := {n: partial[n] for n in names if n in partial}:
                raise ValueError(f"일부만 담은 묶음은 '다 봤다'의 기준이 될 수 없다: {bad}. run_code로 영상 전체에서 "
                                 "조건(사람이 있는 순간, 손이 어떤 위치에 닿은 순간 등)에 맞는 장면을 빠짐없이 뽑는다.")
            scope = {"videos": list(vids), "start_ms": args.get("start_ms"), "end_ms": args.get("end_ms"),
                     "scan": args.get("scan", "tracks"), "step_ms": float(args.get("step_ms") or 500),
                     "sets": names, "criteria": args.get("criteria", ""),
                     "gap_samples": max(0, int(args.get("gap_samples") if args.get("gap_samples") is not None
                                              else GAP_DEFAULT))}
            out["scope"] = scope
            return {"scope": scope, "coverage": coverage(self._view(s, out), self.ws)}, {}
        if name == "coverage":
            return coverage(self._view(s, out), self.ws), {}
        if name == "sample_gaps":
            view = self._view(s, out)
            have = view.get("sets", {}).get("gaps", [])
            n = max(1, min(int(args.get("n") or 20), 60))
            got = [sc for sc in sample_gaps(view, self.ws, n, f"{self.id}:{len(have)}")
                   if sc.id not in set(have)]
            out["scenes"] |= {sc.id: sc.to_dict() for sc in got}
            out["sets"] |= {"gaps": have + [sc.id for sc in got]}
            return {"set": "gaps", "added": len(got), "total": len(have) + len(got), "top": scene_rows(got)}, {}
        if name == "finish":
            known = self._known(s, out)
            ids = [i for i in args.get("scene_ids", []) if i in known]
            unknown = [i for i in args.get("scene_ids", []) if i not in known]
            view = self._view(s, out)
            cov = coverage(view, self.ws) if view.get("scope") else None
            if view.get("mode") == "all" and args["status"] in ("candidates", "not_found"):
                missing = cov["missing"] if cov else coverage(view, self.ws)["missing"]
                if missing:
                    raise ValueError("끝까지 확인의 기준을 아직 못 채웠다: " + "; ".join(missing)
                                     + ". 다 채우거나, 여기서 멈추려면 status='stopped'(사용자에게 먼저 묻는다).")
            empty = args["status"] in ("not_found", "stopped") or (args["status"] == "candidates" and not ids)
            if empty and not s.get("finishing"):
                # 사람이 그만하라고 하기 전에는 못 찾은 채로 끝내지 않는다: 먼저 더 찾을지 묻는다
                out["pending"] = {"kind": "more", "status": args["status"]}
                return {"ok": False, "asked": "끝내기 전에 사용자에게 더 찾을지 묻는다. 답은 다음 메시지로 온다."}, {}
            done: dict = {"status": "done"}
            picked = []
            if view.get("mode") == "all" and self.judge is not None and self.judge.local:
                # no를 버려도 되는지 시험하기 전까지: no 표본을 사람에게 보여 준다(finish를 막지 않는다)
                picked = no_sample(view, self.id)
                out["shown"] |= {i: NO_SAMPLE_NOTE for i in picked if i not in view["shown"]}
                view = {**view, "shown": {**view["shown"], **out["shown"]}, "no_sample": picked}
                done["no_sample"] = picked
                cov = coverage(view, self.ws) if view.get("scope") else None
                self.trace("no_sample", scenes=picked)
            result = {"status": args["status"], "summary": args.get("summary", ""), "scene_ids": ids,
                      "scenes": [known[i] for i in ids], "mode": view.get("mode", ""), "coverage": cov}
            if picked:
                result["no_sample"] = picked
            if unknown:
                result["unknown_ids"] = unknown
            return {"ok": True, "unknown_ids": unknown, "no_sample_shown": len(picked)}, done | {"result": result}
        raise ValueError(f"없는 도구: {name}")

    def _view(self, s: State, out: dict) -> dict:
        """이번 도구 마디에서 바뀐 것까지 합친 상태(범위 계산용)."""
        return {**s, "scenes": self._known(s, out), "sets": {**s.get("sets", {}), **out["sets"]},
                "verdicts": {**s.get("verdicts", {}), **out["verdicts"]}, "shown": {**s.get("shown", {}), **out["shown"]},
                "scope": out.get("scope", s.get("scope")), "mode": out.get("mode", s.get("mode", ""))}

    def _judge(self, args: dict, s: State, out: dict) -> dict:
        if self.judge is None:
            raise RuntimeError("판단 모델이 없다")
        q = args["question"].strip()
        if not q:
            raise ValueError("question이 비었다")
        known = self._known(s, out)
        if args.get("scene_ids"):
            ids = list(args["scene_ids"])
        elif args.get("set"):
            sets = {**s.get("sets", {}), **out["sets"]}
            if args["set"] not in sets:
                raise ValueError(f"없는 묶음: {args['set']} (있는 것: {sorted(sets)})")
            ids = sets[args["set"]]
        else:
            raise ValueError("set이나 scene_ids가 필요하다")
        unknown = [i for i in ids if i not in known]
        verdicts = {**s.get("verdicts", {}), **out["verdicts"]}
        todo = [i for i in ids if i in known and verdicts.get(i, {}).get("question") != q]
        limit = max(1, min(int(args.get("limit") or 20), MAX_JUDGE))
        pick, rest = todo[:limit], todo[limit:]
        items = [(sc, self.ws.scene_photos(sc, args.get("mode", "crop"), float(args.get("step_ms") or 500)))
                 for sc in (Scene.from_dict(known[i]) for i in pick)]
        jr = self.judge.run(items, q)
        paths = {sc.id: [p.path for p in ps] for sc, ps in items}
        rows, no, errors = [], [], []
        for v in jr.verdicts:
            if v.answer == "error":
                errors.append({"id": v.scene_id, "error": v.reason})
                continue
            out["verdicts"][v.scene_id] = {"question": q, "answer": v.answer, "reason": v.reason, "at_ms": v.at_ms,
                                           "photos": paths.get(v.scene_id, [])}
            if v.answer == "no":
                no.append(v.scene_id)
            else:
                rows.append({"id": v.scene_id, "answer": v.answer, "reason": v.reason, "at_ms": v.at_ms})
        res = {"question": q, "judged": len(jr.verdicts) - len(errors),
               "reused": sum(v.cached for v in jr.verdicts), "yes_or_unsure": rows, "no_ids": no,
               "not_judged_yet": len(rest) + len(jr.skipped)}
        if errors:
            res["errors"] = errors
        if unknown:
            res["unknown_ids"] = unknown
        unsure = sum(r["answer"] == "unsure" for r in rows)
        if res["judged"] >= 5 and unsure * 2 > res["judged"]:
            res["note"] = (f"모름이 {res['judged']}개 중 {unsure}개다. 같은 방법으로 더 보지 말고 step_ms를 줄이거나, "
                           "crop으로 크게 보거나, 질문을 바꾼다. 그럴듯한 모름 장면은 show로 사람에게 보여 준다.")
        wide = [sc.id for sc, ps in items if _max_gap(ps) > WIDE_GAP_MS]
        if wide:
            res["gap_warning"] = (f"{len(wide)}장면은 칸 간격이 {WIDE_GAP_MS / 1000:.0f}초를 넘었다(장면이 길어 칸 수 "
                                  f"{MAX_SHOTS}개로 줄였거나 step_ms가 크다). 짧은 동작은 칸 사이에 빠졌을 수 있다. "
                                  "손동작이면 장면을 동작 앞뒤 몇 초로 쪼개거나 step_ms를 줄여 다시 본다.")
        if jr.budget_hit:
            res["stopped"] = f"비용 한도에 걸려 {len(jr.skipped)}장면은 보내지 않았다. 사람에게 더 쓸지 묻는다."
            out["pending"] = {"kind": "budget"}
        return res

    def _run_code(self, args: dict, call_id: str, s: State, out: dict) -> dict:
        if self.sandbox is None:
            raise RuntimeError("격리 실행 환경이 없다")
        if self._needs_ok(tc_of("run_code", args)) and s.get("replies", {}).get(call_id) != "ok":
            return {"error": "사람이 이 긴 GPU 작업을 허락하지 않았다. 더 짧게 나누거나 다른 방법을 쓴다."}
        data = self.ws.code_data(args.get("videos"), self.dir / "code")
        gpu = bool(args.get("gpu"))
        with gpu_lock() if gpu else nullcontext():  # 판단 서버·전처리와 GPU를 나눠 쓰지 않는다
            run = self.sandbox.run(args["code"], data, int(args.get("timeout_s") or 300), gpu)
        if gpu and not run.reused:
            self.ledger.add_gpu(self.id, "run_code", run.seconds, note=str(args.get("purpose", ""))[:200])
        res = run.to_dict()
        r = run.result
        if isinstance(r, dict) and isinstance(r.get("scenes"), list):
            scenes, bad = self.ws.code_scenes(r["scenes"], f"code:{call_id}")
            name = args.get("name") or f"code{len(s.get('sets', {})) + len(out['sets']) + 1}"
            out["scenes"] |= {sc.id: sc.to_dict() for sc in scenes}
            out["sets"] |= {name: list(dict.fromkeys(sc.id for sc in scenes))}
            if len(r["scenes"]) > MAX_CODE_SCENES:
                out["partial"] |= {name: f"run_code: {len(r['scenes'])}개 중 {MAX_CODE_SCENES}개만 받았다(조건을 좁힌다)"}
            res["result"] = {k: v for k, v in r.items() if k != "scenes"}
            res["set"] = {"name": name, "count": len(scenes), "top": scene_rows(scenes)}
            if bad:
                res["set"]["rejected"] = bad[:20]
        return res

    def _gpu_minutes(self, tc: dict) -> int:
        """사람에게 물어야 할 GPU 작업이면 예상(최대) 분, 아니면 0."""
        args = tc.get("args", {})
        if tc["name"] == "run_code" and args.get("gpu") and int(args.get("timeout_s") or 0) > ASK_OVER_S:
            return round(int(args["timeout_s"]) / 60)
        if tc["name"] == "scan_pose":
            try:
                est = self.ws.pose_estimate_s(args)
            except (OSError, ValueError):
                return 0
            return round(est / 60) if est > ASK_OVER_S else 0
        return 0

    def _needs_ok(self, tc: dict) -> bool:
        return self._gpu_minutes(tc) > 0

    def ask(self, s: State) -> dict:
        """사람에게 묻는다. interrupt 앞에는 부작용이 없어야 한다(이어 할 때 이 마디가 처음부터 다시 돈다)."""
        if (s.get("pending") or {}).get("kind") == "more":
            return self._ask_more(s)
        if (s.get("pending") or {}).get("kind") == "budget":
            reply = interrupt({"kind": "budget", "message": self.budget_question(s), "options": ["더 찾기", "그만"],
                               "mode": s.get("mode", "")})
            n = s.get("asks", 0) + 1
            upd: dict[str, Any] = {"pending": None, "asks": n}
            note = self._mode_note(reply, s)
            if note:
                upd["mode"] = reply["mode"]
            if reply.get("more"):
                self.ledger.raise_limit(self.id, RAISE_KRW, key=f"ask{n}")
                self.trace("raise", add_krw=RAISE_KRW, ask=n)
                msg = f"사용자가 더 찾기를 허락해 비용 한도가 {RAISE_KRW}원 늘었다. 계속한다."
            else:
                self.trace("stop", reason="user", ask=n)
                upd["finishing"] = True
                msg = "사용자가 여기서 그만하기로 했다. 더 보지 말고 지금까지 본 것으로 finish를 불러 정리하라."
            text = msg + (f"\n{note}" if note else "")
            upd["messages"] = [HumanMessage(text)]
            upd["added_chars"] = len(text)
            return upd
        tc = self._open_ask(s)
        args = tc.get("args", {})
        if tc["name"] in ("run_code", "scan_pose"):
            mins = self._gpu_minutes(tc)
            msg = (f"GPU 작업이 최대 {mins}분 걸릴 수 있어요. 진행할까요?" if tc["name"] == "run_code"
                   else f"자세 훑기에 약 {mins}분 걸릴 것 같아요. 진행할까요?")
            reply = interrupt({"kind": "gpu", "message": msg,
                               "detail": str(args.get("purpose", "자세 훑기")), "options": ["진행", "취소"],
                               "mode": s.get("mode", "")})
            self.trace("gpu_ok", ok=bool(reply.get("ok")), call=tc["id"])
            return {"replies": {tc["id"]: "ok" if reply.get("ok") else "no"}}
        reply = interrupt({"kind": "question", "message": args.get("question", ""), "options": args.get("options"),
                           "mode": s.get("mode", "")})
        answer = str(reply.get("answer", ""))
        note = self._mode_note(reply, s)
        if note:
            answer += f"\n({note})"
        upd = {"replies": {tc["id"]: answer}}
        if note:
            upd["mode"] = reply["mode"]
        return upd

    def _ask_more(self, s: State) -> dict:
        """계획 LLM이 못 찾은 채로 끝내려 한다: 더 찾을지 묻는다. "더 찾기"면 남은 한도가 적을 때만 한도를 올린다."""
        msg = self.budget_question(s).replace(" 더 찾아볼까요?", " 아직 못 찾았어요. 더 찾아볼까요?")
        reply = interrupt({"kind": "budget", "message": msg, "options": ["더 찾기", "그만"], "mode": s.get("mode", "")})
        n = s.get("asks", 0) + 1
        upd: dict[str, Any] = {"pending": None, "asks": n}
        note = self._mode_note(reply, s)
        if note:
            upd["mode"] = reply["mode"]
        if reply.get("more"):
            if self.ledger.summary(self.id)["left_krw"] < RAISE_KRW / 2:
                self.ledger.raise_limit(self.id, RAISE_KRW, key=f"ask{n}")
                self.trace("raise", add_krw=RAISE_KRW, ask=n)
            self.trace("more", ask=n)
            text = ("사용자가 더 찾기를 원한다. 아직 쓰지 않은 방법(다른 도구, 다른 묶음, 범위 넓히기, 끝까지 확인)으로"
                    " 이어 간다. 이미 본 장면을 같은 방법으로 다시 보지 않는다.")
        else:
            self.trace("stop", reason="user", ask=n)
            upd["finishing"] = True
            text = "사용자가 여기서 그만하기로 했다. 더 보지 말고 지금까지 본 것으로 finish를 다시 불러 정리하라."
        text += f"\n{note}" if note else ""
        upd["messages"] = [HumanMessage(text)]
        upd["added_chars"] = len(text)
        return upd

    @staticmethod
    def _mode_note(reply: dict, s: State) -> str:
        m = reply.get("mode")
        if m in ("one", "all") and m != s.get("mode"):
            return f"사용자가 검색 방식을 {'하나 찾기(one)' if m == 'one' else '끝까지 확인(all)'}로 바꿨다."
        return ""

    @staticmethod
    def budget_question(s: State) -> str:
        """사람에게 보이는 비용 질문. 금액은 넣지 않는다."""
        judged = set(s.get("verdicts", {}))
        listed = set(scope_scene_ids(s)) if s.get("scope") else {i for ids in s.get("sets", {}).values() for i in ids}
        left = len(listed - judged)
        return f"장면 {len(judged)}개 확인, {left}개 남음. 더 찾아볼까요?" if left else \
            f"장면 {len(judged)}개 확인. 더 찾아볼까요?"

    def _open_ask(self, s: State) -> dict | None:
        """마지막 계획 답에서 사람의 답이 필요한데 아직 못 받은 첫 호출(ask, 긴 GPU 작업)."""
        last = s["messages"][-1]
        if not isinstance(last, AIMessage):
            return None
        done = s.get("replies", {})
        return next((tc for tc in last.tool_calls if tc["id"] not in done and (
            tc["name"] == "ask" or self._needs_ok(tc))), None)

    def fallback(self, s: State, status: str) -> dict:
        """계획 LLM이 finish를 못 부르고 끝날 때의 결과: 보여 준 장면과 yes 판단 장면."""
        known = s.get("scenes", {})
        ids = list(s.get("confirmed", {}))
        ids += [i for i in s.get("shown", {}) if i not in ids]
        ids += [i for i, v in s.get("verdicts", {}).items() if v.get("answer") == "yes" and i not in ids]
        ids = [i for i in ids if i in known]
        return {"status": status, "summary": "", "scene_ids": ids, "scenes": [known[i] for i in ids],
                "mode": s.get("mode", ""), "coverage": coverage(s, self.ws) if s.get("scope") else None}

    # --- 그래프 ---

    def _after_plan(self, s: State) -> str:
        if s.get("status"):
            return END
        if s.get("pending"):
            return "ask"
        last = s["messages"][-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return "answered"
        return "ask" if self._open_ask(s) else "tools"

    def _after_tools(self, s: State) -> str:
        if s.get("status"):
            return END
        return "ask" if s.get("pending") else "plan"

    def _after_ask(self, s: State) -> str:
        if s.get("pending"):
            return "ask"
        last = s["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "ask" if self._open_ask(s) else "tools"
        return "plan"

    def answered(self, s: State) -> dict:
        """도구 없이 글로만 답했다: 그 글을 결과로 두고 끝낸다."""
        r = self.fallback(s, "answered") | {"summary": s["messages"][-1].text}
        return {"status": "answered", "result": r}

    def build(self, checkpointer):
        g = StateGraph(State)
        g.add_node("plan", self.plan)
        g.add_node("tools", self.tools)
        g.add_node("ask", self.ask)
        g.add_node("answered", self.answered)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", self._after_plan, ["tools", "ask", "answered", END])
        g.add_conditional_edges("tools", self._after_tools, ["plan", "ask", END])
        g.add_conditional_edges("ask", self._after_ask, ["plan", "tools", "ask"])
        g.add_edge("answered", END)
        return g.compile(checkpointer=checkpointer)


def tc_of(name: str, args: dict) -> dict:
    return {"name": name, "args": args}


def run(loop: Loop, prompt: str, limit_krw: int = 1000, db: Path | None = None, reply: dict | None = None,
        mode: str = "", on_state: Callable[[dict], None] | None = None) -> dict:
    """처음이면 시작하고, 이미 있으면 멈춘 곳에서 이어 간다. 사람에게 물을 것이 생기면 멈추고
    상태 값에 "question"(interrupt 내용)을 담아 돌려준다. 그 답은 reply로 주고 다시 부른다.
    reply: 비용 질문이면 {"more": bool}, ask 도구면 {"answer": str}, 긴 GPU 작업이면 {"ok": bool}.
    비용 질문과 ask에는 "mode"(one/all)를 더할 수 있다.
    mode: 처음 시작할 때 사람이 정한 방식(없으면 계획 LLM이 정한다).
    on_state: 마디가 끝날 때마다 전체 상태 값으로 부른다(웹 진행 화면용)."""
    from langsmith import tracing_context

    loop.ledger.open_search(loop.id, limit_krw)
    lost = loop.ledger.recover(loop.id)
    if lost:
        loop.trace("recover", lost_calls=lost)
    loop.dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db or loop.dir / "graph.sqlite", check_same_thread=False)
    config = {"configurable": {"thread_id": loop.id}, "recursion_limit": 6 * loop.max_steps + 10}
    try:
        app = loop.build(SqliteSaver(conn))
        snap = app.get_state(config)

        def go(inp) -> None:
            for values in app.stream(inp, config, stream_mode="values", durability="sync"):
                if on_state:
                    on_state(values)

        with tracing_context(enabled=False):
            if not snap.values:
                local = bool(loop.judge is not None and loop.judge.local)
                go({"messages": first_messages(prompt, limit_krw, mode, local), "steps": 0, "status": "",
                    "mode": mode if mode in MODE_NAMES else ""})
            elif snap.interrupts:
                if reply is None:
                    raise ValueError("사람의 답을 기다리는 검색이다(reply 필요)")
                loop.trace("reply", reply=reply)
                go(Command(resume=reply))
            elif snap.next:
                go(None)
        snap = app.get_state(config)
        values = dict(snap.values)
        if snap.interrupts:
            values["question"] = snap.interrupts[0].value
        return values
    finally:
        conn.close()


def scenes_of(values: dict, set_name: str) -> list[Scene]:
    return [Scene.from_dict(values["scenes"][i]) for i in values.get("sets", {}).get(set_name, [])]
