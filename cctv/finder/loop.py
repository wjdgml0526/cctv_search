"""새 검색의 계획 루프(LangGraph): 계획 → 도구 → 계획 … → 끝.

그래프는 두 마디다. plan이 계획 LLM을 한 번 부르고, tools가 그 답의 도구 호출을 실행한다.
도구 호출이 없거나 finish를 부르면 끝난다. 방법·도구·순서는 LLM이 정하고, 코드는 다음만 강제한다.
- 비용: 부르기 전에 장부(cost.Ledger)에 최대 비용을 잡는다. 한도를 넘으면 부르지 않고 멈춘다(status=budget).
  4단계에서 사람에게 더 쓸지 묻는다.
- 단계 수: MAX_STEPS번 계획하면 멈춘다(status=steps).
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
from datetime import datetime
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

from cctv.finder.cost import Ledger, OverBudget
from cctv.finder.photos import Scene
from cctv.finder.tools import TOOLS, Workspace, scene_rows

MODEL = "gpt-6.1-terra"
MAX_STEPS = 40
MAX_OUTPUT = 4000  # 계획 호출 하나의 최대 출력(추론 포함)
OUT_DIR = Path("outputs/finder")

SYSTEM = """너는 CCTV 영상에서 사용자가 말한 장면을 찾는 검색 계획자다. 도구를 골라 쓰고, 결과를 보고 계획을 고친다.

원칙
- 가장 적은 비용으로 찾는다. 비용 한도는 넘지 말라는 선이지 채울 목표가 아니다.
  돈이 드는 일(사진을 보는 것) 앞에는 왜 필요한지와 대략의 양을 한 줄로 적는다.
- 처음에 overview를 한 번 부르고, 요청이 '하나 찾기'(하나만 찾으면 됨)인지 '끝까지 확인'(빠짐없이 봐야 함)인지
  판단해 근거와 함께 적는다.
- 구역 이름은 모델이 붙인 것이라 틀릴 수 있다. 위치가 중요하면 look으로 화면을 보고 확인한다.
- rank 점수는 순서를 정하는 단서일 뿐이다. 점수가 높아도 정답이 아닐 수 있고, 낮아도 정답일 수 있다.
- 장면은 번호(id)로 가리킨다. 도구 결과에 없는 번호를 지어내지 않는다.
- 사람이 확인하기 전에는 찾았다고 단정하지 않는다. finish의 summary에는 본 범위와 보지 않은 것을 함께 적는다.
- 사용자에게 보이는 글은 한국어로 쓴다."""


def _merge(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    scenes: Annotated[dict, _merge]  # 장면 번호 → Scene.to_dict()
    sets: Annotated[dict, _merge]  # 묶음 이름 → 장면 번호들(순서대로)
    steps: int
    status: str  # "" 진행 중 / done / answered / budget / steps
    result: dict
    last_input: int  # 직전 계획 호출의 실제 입력 토큰
    added_tokens: Annotated[int, add]  # 그 뒤에 더한 사진 토큰(어림)
    added_chars: Annotated[int, add]  # 그 뒤에 더한 글자 수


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


def first_messages(prompt: str, limit_krw: int) -> list:
    return [SystemMessage(SYSTEM),
            HumanMessage(f"요청: {prompt}\n비용 한도: {limit_krw}원(넘으면 사람에게 더 쓸지 묻는다).")]


def _refused_before_billing(e: Exception) -> bool:
    """보내기 전에 거절돼 청구되지 않았다고 볼 수 있는 오류(잘못된 요청, 인증, 요청 수 제한)."""
    import openai

    return isinstance(e, openai.BadRequestError | openai.AuthenticationError | openai.PermissionDeniedError
                      | openai.NotFoundError | openai.RateLimitError)


class Loop:
    def __init__(self, search_id: str, chat, ledger: Ledger, ws: Workspace, model: str = MODEL,
                 out_dir: Path = OUT_DIR, max_steps: int = MAX_STEPS, max_output: int = MAX_OUTPUT,
                 refused: Callable[[Exception], bool] = _refused_before_billing):
        self.id, self.chat, self.ledger, self.ws, self.model = search_id, chat, ledger, ws, model
        self.dir = out_dir / search_id
        self.max_steps, self.max_output, self.refused = max_steps, max_output, refused

    # --- 기록 ---

    def trace(self, kind: str, **data) -> None:
        """사람이 읽는 기록(이어 하면 같은 마디가 두 번 적힐 수 있다). 체크포인트가 기준이다."""
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / "trace.jsonl", "a") as f:
            f.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), "kind": kind, **data},
                               ensure_ascii=False, default=str) + "\n")

    def money(self) -> str:
        s = self.ledger.summary(self.id)
        return f"[비용] 지금까지 {s['spent_krw']:.0f}원, 한도 {s['limit_krw']:.0f}원"

    # --- 마디 ---

    def plan(self, s: State) -> dict:
        if s.get("steps", 0) >= self.max_steps:
            self.trace("stop", reason="steps")
            return {"status": "steps"}
        msgs = s["messages"]
        if s.get("last_input"):
            est = s["last_input"] + s.get("added_chars", 0) + s.get("added_tokens", 0)
        else:
            est = _chars(msgs) + len(json.dumps(TOOLS, ensure_ascii=False)) + s.get("added_tokens", 0)
        try:
            cid = self.ledger.reserve(self.id, "plan", self.model, est, self.max_output)
        except OverBudget as e:
            self.trace("stop", reason="budget", need_krw=e.need_krw, left_krw=e.left_krw)
            return {"status": "budget"}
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
                   output_tokens=u["output_tokens"], krw=krw)
        return {"messages": [ai], "steps": s.get("steps", 0) + 1, "last_input": u["input_tokens"],
                "added_tokens": -s.get("added_tokens", 0), "added_chars": -s.get("added_chars", 0)}

    def tools(self, s: State) -> dict:
        ai: AIMessage = s["messages"][-1]
        out: dict[str, Any] = {"messages": [], "scenes": {}, "sets": {}}
        images: list = []
        for tc in ai.tool_calls:
            name, args = tc["name"], tc.get("args", {})
            try:
                content, extra = self._run(name, args, s, out, images)
            except Exception as e:  # noqa: BLE001  도구 오류는 LLM에게 알려 고치게 한다
                content, extra = {"error": f"{type(e).__name__}: {e}"}, {}
            out |= extra
            text = json.dumps(content, ensure_ascii=False)
            if name != "finish":
                text += "\n" + self.money()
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

    def _run(self, name: str, args: dict, s: State, out: dict, images: list) -> tuple[dict, dict]:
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
            res = {"set": set_name, "count": len(scenes), "top": scene_rows(scenes)}
            if missing:
                res["no_clip_index"] = missing
            return res, {}
        if name == "finish":
            known = {**s.get("scenes", {}), **out["scenes"]}
            ids = [i for i in args.get("scene_ids", []) if i in known]
            unknown = [i for i in args.get("scene_ids", []) if i not in known]
            result = {"status": args["status"], "summary": args.get("summary", ""), "scene_ids": ids,
                      "scenes": [known[i] for i in ids]}
            if unknown:
                result["unknown_ids"] = unknown
            return {"ok": True, "unknown_ids": unknown}, {"status": "done", "result": result}
        raise ValueError(f"없는 도구: {name}")

    # --- 그래프 ---

    @staticmethod
    def _after_plan(s: State) -> str:
        if s.get("status"):
            return END
        return "tools" if s["messages"][-1].tool_calls else "answered"

    def answered(self, s: State) -> dict:
        """도구 없이 글로만 답했다: 그 글을 결과로 두고 끝낸다."""
        return {"status": "answered", "result": {"status": "answered", "summary": s["messages"][-1].text}}

    def build(self, checkpointer):
        g = StateGraph(State)
        g.add_node("plan", self.plan)
        g.add_node("tools", self.tools)
        g.add_node("answered", self.answered)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", self._after_plan, ["tools", "answered", END])
        g.add_conditional_edges("tools", lambda s: END if s.get("status") else "plan", ["plan", END])
        g.add_edge("answered", END)
        return g.compile(checkpointer=checkpointer)


def run(loop: Loop, prompt: str, limit_krw: int = 1000, db: Path | None = None) -> dict:
    """처음이면 시작하고, 이미 있으면 멈춘 곳에서 이어 간다. 끝난 상태(값)를 돌려준다."""
    from langsmith import tracing_context

    loop.ledger.open_search(loop.id, limit_krw)
    lost = loop.ledger.recover(loop.id)
    if lost:
        loop.trace("recover", lost_calls=lost)
    loop.dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db or loop.dir / "graph.sqlite", check_same_thread=False)
    config = {"configurable": {"thread_id": loop.id}, "recursion_limit": 4 * loop.max_steps + 10}
    try:
        app = loop.build(SqliteSaver(conn))
        snap = app.get_state(config)
        with tracing_context(enabled=False):
            if not snap.values:
                app.invoke({"messages": first_messages(prompt, limit_krw), "steps": 0, "status": ""},
                           config, durability="sync")
            elif snap.next:
                app.invoke(None, config, durability="sync")
        return app.get_state(config).values
    finally:
        conn.close()


def scenes_of(values: dict, set_name: str) -> list[Scene]:
    return [Scene.from_dict(values["scenes"][i]) for i in values.get("sets", {}).get(set_name, [])]
