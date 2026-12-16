"""에이전트 검색: terra가 프롬프트를 보고 필요한 툴만 불러 후보를 고르고, 고른 것만 판단한다.

LangGraph로 단계를 잇는다: think(모델) → 툴 하나씩 → judge면 prepare → send → wait → review → maybe → (wait) → show.
사람에게 묻는 것은 모두 human 단계에서 한다. 이어 할 때 그 단계가 처음부터 다시 돌기 때문에,
돈이 드는 일(모델 호출, 사진 보내기)과 같은 단계에 두지 않는다.
대화와 진행은 <검색>.sqlite에, 보낸 사진과 답은 .state.json(예전 Batch 검색은 .batch.json)에 남는다.
사진은 일반 API로 30장씩 판단한다(live.py). 새 검색은 원본 크기 사진(sheet.py)을 보내기 직전에 만들고,
예전 검색은 미리 만든 격자로, 예전 Batch 상태는 Batch로 이어 간다.

코드가 지키는 것: 구역이 헷갈리면 사람에게 묻기, 누적 auto_limit장을 넘기 전에 묻기,
"찾았다"는 사람만 고르기, 같은 사진을 두 번 보내지 않기, 한 번 고를 때 모델 호출 MAX_THINK번까지.
"""

import os

# 대화를 LangSmith로 보내지 않는다. 불러오기 전에 정해야 한다
for _k in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
    os.environ[_k] = "false"

import json
import sqlite3
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith.run_helpers import tracing_context

from cctv.batch import BatchRun, save_scenes
from cctv.rank import plan_rank, rank_zone_question, scores, tiers, zones_by_answer
from cctv.tools import TOOLS, Finder
from cctv.zones import choose_zones, zone_question, zones_by_human

MAX_THINK = 6
MAYBE = 0.4  # 기준값 아래라도 이 점수 이상이면, 고른 후보를 다 본 뒤 촘촘히 다시 보고 사람에게 보여 준다
CONFIG = {"configurable": {"thread_id": "search"}, "recursion_limit": 10_000}
SYSTEM = (
    "You search fixed CCTV footage for what the user's request describes. Use only the tools you need. "
    "A candidate is a photo: a grid of crops of one track in one time window. Finding candidates is free; "
    "judge costs money per photo. First judge the candidates most likely to show the request, and "
    "leave the rest for later: nothing is thrown away, and if nothing is found you can search wider "
    "next time. Do not leave out candidates only because they might not show it. "
    "The detector can miss or misclassify objects. Candidate ids stay valid during the whole search. "
    "Write reasons and questions in Korean.\n\n"
)


class State(TypedDict, total=False):
    prompt: str
    messages: list[Any]  # 이번에 고르는 동안의 대화. 판단이 끝나면 history로 줄여 새로 시작한다
    history: list[str]
    defs: dict[str, dict]
    zones_raw: dict[str, dict]  # 모델이 고른 구역
    zones: dict[str, dict]  # 정해진 구역(사람이 고쳤을 수 있다)
    thinks: int
    call: dict | None  # 지금 처리하는 툴 호출
    queue: list[list]  # 보낼 [트랙 id, 격자]
    part: int  # 이 judge에서 몇 번째 묶음
    sent: int  # 이 judge에서 보낸 장수
    denied: int
    budget_until: int  # 사람이 허락한 누적 장수. 이 안에서는 다시 묻지 않는다
    question: dict | None
    status: str
    tier: int | None  # 정렬 검색: 지금 보는 점수 묶음 번호. None이면 아직 구역을 정하는 중


class AgentSearch:
    SKIP = "이 후보는 보내지 않기"  # 장수를 물을 때 두 번째 선택지
    def __init__(self, chat, zone_llm, finder: Finder, run: BatchRun, write, zones_dir: Path):
        """chat: 툴이 묶인 LangChain 채팅 모델. zone_llm: 구역을 고르는 LLM. write(state) → 결과 경로."""
        self.chat, self.zone_llm, self.finder, self.run, self.write = chat, zone_llm, finder, run, write
        self.zones_dir = zones_dir
        self.st = run.state

    # 모델

    def think(self, s: State) -> dict:
        if s["thinks"] >= MAX_THINK:
            return self._ask("think", f"에이전트가 {MAX_THINK}번 안에 볼 후보를 정하지 못했습니다.", ["더 찾게 하기", "그만"])
        system = SystemMessage(SYSTEM + self.finder.summary())
        with tracing_context(enabled=False):
            m = self.chat.invoke([system, *s["messages"]])
        u = m.usage_metadata or {}
        plan = self.st["usage"]["plan"]
        plan["calls"] += 1
        plan["prompt_tokens"] += u.get("input_tokens", 0)
        plan["completion_tokens"] += u.get("output_tokens", 0)
        self.run.save()
        out = {"messages": [*s["messages"], m], "thinks": s["thinks"] + 1}
        if not m.tool_calls and not m.invalid_tool_calls:
            text = m.text if isinstance(m.text, str) else m.text()
            out |= self._ask("idle", f"에이전트: {text}", ["계속 찾기", "그만"])
        return out

    # 툴 하나씩

    def pick(self, s: State) -> dict:
        """아직 답하지 않은 첫 툴 호출을 정한다. 다 답했으면 call은 None."""
        done = {m.tool_call_id for m in s["messages"] if isinstance(m, ToolMessage)}
        last = next(m for m in reversed(s["messages"]) if isinstance(m, AIMessage))
        for c in last.invalid_tool_calls:
            if c["id"] not in done:
                return self._reply(s, c["id"], {"error": "인자를 읽지 못했다"}) | {"call": None}
        for c in last.tool_calls:
            if c["id"] not in done:
                return {"call": {"id": c["id"], "name": c["name"], "args": c["args"]}}
        return {"call": None}

    def tool(self, s: State) -> dict:
        c = s["call"]
        try:
            photos = self.finder.find(c["name"], c["args"], s["defs"], s["zones"])
        except (KeyError, TypeError, ValueError) as e:
            return self._reply(s, c["id"], {"error": f"{type(e).__name__}: {e}"})
        cid = f"c{len(s['defs']) + 1}"
        sent = self._sent()
        new = sum(self.finder.grid(p) not in sent for p in photos)
        res = {"candidates": cid, "photos": len(photos), "not_yet_judged": new, "tracks": len({t for t, _ in photos})}
        return self._reply(s, c["id"], res) | {"defs": s["defs"] | {cid: {"tool": c["name"], "args": c["args"]}}}

    def zone_choose(self, s: State) -> dict:
        """카메라 하나씩 구역을 고른다. 헷갈리면 다음 단계에서 사람에게 묻는다."""
        cam = self._zone_todo(s)
        raw = s["zones_raw"].get(cam) or choose_zones(self.zone_llm, s["prompt"], self.finder.zone_files[cam])
        out = {"zones_raw": s["zones_raw"] | {cam: raw}}
        if raw["unsure"]:
            q = zone_question(raw, cam, s["prompt"], self.finder.zone_files[cam], self.zones_dir)
            return out | {"question": {"kind": "zone", "camera": cam, **q}}
        return out | self._set_zone(s, cam, {**raw, "by": "model"})

    def user(self, s: State) -> dict:
        a = s["call"]["args"]
        opts = [str(o) for o in a.get("options") or []]
        if len(opts) < 2 or not str(a.get("question", "")).strip():
            return self._reply(s, s["call"]["id"], {"error": "질문과 선택지 2개 이상이 필요하다"})
        return self._ask("user", str(a["question"]), opts)

    # 판단

    def prepare(self, s: State) -> dict:
        a = s["call"]["args"]
        try:
            ids = a["candidates"]
            if not isinstance(ids, list) or not str(a["subject"]).strip():
                raise ValueError("candidates는 번호 목록이고 subject가 있어야 한다")
            photos = set().union(*[self.finder.resolve(c, s["defs"], s["zones"]) for c in ids])
            attrs = [str(x).strip() for x in a.get("attributes") or [] if str(x).strip()]
        except (KeyError, TypeError, ValueError) as e:
            return self._reply(s, s["call"]["id"], {"error": f"{type(e).__name__}: {e}"})
        sent = self._sent()
        queue = [[p[0], self.finder.grid(p)] for p in self.finder.ordered(photos) if self.finder.grid(p) not in sent]
        if not queue:
            return self._reply(s, s["call"]["id"], {"error": "모두 이미 판단한 사진이다", **self._left()})
        if not self.st["query"]["subject"]:
            q = {"targets": [], "question": s["prompt"], "subject": str(a["subject"]).strip()}
            self.st["query"] = {**q, "attributes": list(dict.fromkeys(attrs))}
            self.run.save()
        return {"queue": queue, "part": 0, "sent": 0, "denied": 0}

    def gate(self, s: State) -> dict:
        """다음 묶음을 보내기 전에: 장수 한도, 누적 auto_limit 확인. 한 번 허락하면 auto_limit장만큼 더 보낸다."""
        n, total = len(self._next(s)), len(self._sent())
        if not n:
            return {}  # 장수 한도. maybe로 간다
        if total + n > max(self.run.auto_limit, s.get("budget_until", 0)):
            n = self._budget(s)
            why = s["call"]["args"].get("reason", "")
            text = f"지금까지 {total}장을 봤습니다. {n}장을 더 보낼까요? {why}".strip()
            return self._ask("budget", text, ["보내기", self.SKIP, "그만"])
        return {}

    def send(self, s: State) -> dict:
        """같은 이름표(key)의 묶음이 있으면 다시 보내지 않는다."""
        key = f"{s['call']['id']}:{s['part']}"
        chunk = next((c for c in self.st["chunks"] if c.get("key") == key), None)
        if chunk is None:
            new = self._next(s)
            base = len(self.st["items"])
            self.st["items"] += [[tid, g, 0] for tid, g in new]
            self.run.submit(list(range(base, base + len(new))), key=key)
            chunk = self.st["chunks"][-1]
        elif chunk["status"] == "submitting":
            self.run.recover(chunk)
        n = len(chunk["idx"])
        return {"queue": s["queue"][n:], "sent": s["sent"] + n, "part": s["part"] + 1}

    def wait(self, s: State) -> dict:
        c = self.st["chunks"][-1]
        if c["status"] == "submitting":
            self.run.recover(c)
        if c["status"] == "sent":
            self.run.wait(c)
        bad = self.run.failed(c)
        if bad and not c.get("handled"):
            return self._ask("failed", f"판단 {len(bad)}장이 실패했습니다. 다시 보낼까요?", ["다시 보내기", "건너뛰기"])
        return {}

    def resend(self, s: State) -> dict:
        c = self.st["chunks"][-1]
        if not c.get("handled"):
            bad = self.run.failed(c)
            c["handled"] = True  # submit이 함께 저장하므로 꺼져도 두 번 보내지 않는다
            self.run.submit(bad, resend=True, key=c["key"] if self._is_dense(c) else None)
        return {}

    def review(self, s: State) -> dict:
        hits = self.run.matches()
        md = self.write(self.st)
        if hits:
            text = f"후보 {len(hits)}장이 기준값 이상입니다. 결과를 보고 골라 주세요: {md}"
            return self._ask("hits", text, ["찾았다", "없다(다음으로)"], {"photos": sorted(hits)})
        return {}

    def maybe(self, s: State) -> dict:
        """고른 후보를 다 봤거나 장수 한도에 걸렸을 때: 아직 묻지 않은 애매한 장면을 모아 촘촘한 사진을 만든다."""
        idx = self.run.matches(MAYBE)
        if not idx:
            return {"status": "limit"} if s["queue"] else {}
        if self._scenes(s):
            return {}  # 만든 뒤 꺼졌다 이어 하는 경우
        key = f"{s['call']['id']}:dense"
        scenes = self._find_scenes(idx, key)
        plans = {}
        if self.run.dense:
            plans = {(sc["track"], a, b): self.finder.dense(sc["track"], a, b) for sc in scenes for a, b in sc["todo"]}
        made = self._make([p for ps in plans.values() for p in ps])
        new = []
        for sc in scenes:
            for a, b in sc.pop("todo"):
                for p in plans.get((sc["track"], a, b), []):
                    if p in made:
                        sc["dense"].append(len(self.st["items"]))
                        new.append(len(self.st["items"]))
                        self.st["items"].append([sc["track"], p, 0])
        self.st.setdefault("scenes", []).extend(scenes)
        if new:
            self.run.log(f"애매한 사진 {len(idx)}장을 0.2초 간격 {len(new)}장으로 다시 본다")
            self.run.submit(new, key=key)
        else:
            self.run.save()
        return {}

    def show(self, s: State) -> dict:
        scenes = self._scenes(s)
        md = self.write(self.st)
        md = save_scenes(self.st, scenes, md.with_name(md.stem + ".maybe.md"))
        text = f"아직 못 찾았습니다. {MAYBE}점 이상이던 장면이 {len(scenes)}개 있습니다. 보고 골라 주세요: {md}"
        groups = [[*sc["photos"], *sc["dense"]] for sc in scenes]
        return self._ask("maybe", text, ["이 중에 있다", "없다(다음으로)", "그만"], {"scenes": groups})

    def report(self, s: State) -> dict:
        """판단 결과를 글로 줄여 새 대화를 시작한다(오래 기다린 뒤에도 이어지게)."""
        if not self._left()["not_yet_judged"]:
            return {"status": "not_found"}
        a = s["call"]["args"]
        used = {c: s["defs"][c] for c in a["candidates"]}
        dense = self._dense_ids()
        judged = [(self.st["answers"].get(str(i)) or {}, it) for i, it in enumerate(self.st["items"]) if i not in dense][-max(1, s["sent"]):]
        top = sorted((x for x, _ in judged if "p" in x), key=lambda x: -x["p"])[:5]
        line = (
            f"judge {json.dumps(used, ensure_ascii=False)}: {s['sent']} photos sent, not found. "
            f"The user rejected {s['denied']} matches. Best answers: "
            + json.dumps([{"score": x["p"], "reason": x.get("reason", "")} for x in top], ensure_ascii=False)
            + f". {self._left()['not_yet_judged']} photos are not judged yet."
        )
        return self._restart(s, [*s["history"], line])

    # 사람

    def human(self, s: State) -> dict:
        q = s["question"]
        a = interrupt(_payload(q))
        kind, first, out = q["kind"], a[0], {"question": None}
        stop = {**out, "status": "stopped"}
        if kind == "think":
            return stop if first else {**out, "thinks": 0}
        if kind == "idle":
            return stop if first else {**out, "messages": [*s["messages"], HumanMessage("계속 찾아 주세요.")]}
        if kind == "user":
            return {**out, **self._reply(s, s["call"]["id"], {"answer": [q["options"][i] for i in a]})}
        if kind == "zone":
            cam = q["camera"]
            return {**out, **self._set_zone(s, cam, zones_by_human(s["zones_raw"][cam], self.finder.zone_files[cam], a))}
        if kind == "budget":
            if first == 2:
                return stop
            if first == 0:
                return {**out, "budget_until": len(self._sent()) + self._budget(s)}
            if s["sent"]:
                return {**out, "queue": []}
            return {**out, **self._reply(s, s["call"]["id"], {"error": "사용자가 이 후보는 보내지 말라고 했다"})}
        if kind == "failed":
            return {**out, "call": {**s["call"], "resend": first == 0, "skip": first == 1}}
        if kind == "hits":
            if first == 0:
                return {**out, "status": "found"}
            return {**out, "denied": s["denied"] + self._deny()}
        if kind == "maybe":
            if first == 0:
                return {**out, "status": "found"}
            if first == 2:
                return stop
            return {**out, "denied": s["denied"] + self._deny_scenes(s)}
        raise ValueError(kind)

    def after_human(self, s: State) -> str:
        if s.get("status"):
            return "finish"
        c = s.get("call") or {}
        if c.get("name") == "judge":
            if c.get("resend"):
                return "resend_mark"
            if c.get("skip"):
                return "skip_failed"
            if not s.get("queue") and s.get("sent"):
                return "maybe"
            return "gate" if s.get("queue") else "pick"
        return "zone" if c.get("name") == "find_in_zone" else "pick"  # pick은 남은 툴이 없으면 think로 간다

    # 도우미

    def _ask(self, kind: str, text: str, options: list[str], data: dict | None = None) -> dict:
        """data: 화면에 함께 보여 줄 것(사진 번호 등). 터미널에서는 쓰지 않는다."""
        q = {"kind": kind, "text": text, "options": options, "multi": False, "default": None}
        return {"question": q | ({"data": data} if data else {})}

    def _reply(self, s: State, call_id: str, res: dict) -> dict:
        m = ToolMessage(json.dumps(res, ensure_ascii=False), tool_call_id=call_id)
        return {"messages": [*s["messages"], m], "call": None}

    def _restart(self, s: State, history: list[str]) -> dict:
        return {"history": history, "messages": [first_message(s["prompt"], history, s["defs"])], "thinks": 0, "call": None}

    def _sent(self) -> set[str]:
        """처음 보는 사진들. 촘촘히 다시 본 사진은 장수에 세지 않는다."""
        dense = self._dense_ids()
        return {it[1] for i, it in enumerate(self.st["items"]) if i not in dense}

    def _left(self) -> dict:
        return {"not_yet_judged": len(self.finder.photos) - len(self._sent())}

    def _budget(self, s: State) -> int:
        """한 번 물을 때 허락받는 장수."""
        n = max(len(self._next(s)), min(len(s["queue"]), self.run.auto_limit))
        return min(n, self.run.limit - len(self._sent())) if self.run.limit else n

    def _next(self, s: State) -> list[list]:
        room = self.run.chunk
        if self.run.limit:
            room = min(room, self.run.limit - len(self._sent()))
        return s["queue"][: max(0, room)]

    def _scenes(self, s: State) -> list[dict]:
        """이 judge에서 모은 애매한 장면들."""
        key = f"{s['call']['id']}:dense"
        return [sc for sc in self.st.get("scenes", []) if sc["key"] == key]

    @staticmethod
    def _is_dense(chunk: dict) -> bool:
        return str(chunk.get("key", "")).endswith(":dense")

    def _window(self, i: int) -> tuple[float, float] | None:
        tid, grid, _ = self.st["items"][i]
        return self.finder.span_of(tid, grid)

    def _find_scenes(self, idx: list[int], key: str) -> list[dict]:
        """트랙마다 겹치는 시간을 합친 장면들. todo: 아직 다시 보지 않았고 사람이 "없다"고도 하지 않은 시간."""
        dense = self._dense_ids()
        seen: dict[str, list] = {}
        for sc in self.st.get("scenes", []):
            if sc["span"]:
                seen.setdefault(sc["track"], []).append(sc["span"])
        for i in self.st["denied"]:
            if i not in dense and (w := self._window(i)):
                seen.setdefault(self.st["items"][i][0], []).append(w)
        out: list[dict] = []
        for tid, w, i in sorted((self.st["items"][i][0], self._window(i) or (), i) for i in idx if i not in dense):
            last = out[-1] if out else None
            if w and last and last["track"] == tid and last["span"] and w[0] <= last["span"][1]:
                last["span"][1] = max(last["span"][1], w[1])
                last["photos"].append(i)
            else:
                out.append({"key": key, "track": tid, "span": list(w), "photos": [i], "dense": []})
        for sc in out:
            sc["todo"] = _minus(sc["span"], seen.get(sc["track"], [])) if sc["span"] else []
        return out

    def _make(self, paths: list[str]) -> set[str]:
        """영상마다 만들고, 만들지 못한 사진은 뺀다(그 장면은 처음 사진으로 보여 준다)."""
        def failed(video, e):
            self.run.log(f"촘촘한 사진을 만들지 못했다: {video} ({type(e).__name__}: {e})")

        self.finder.prepare(paths, on_error=failed)
        return {p for p in paths if Path(p).exists()}

    def _dense_ids(self) -> set[int]:
        return {i for sc in self.st.get("scenes", []) for i in sc["dense"]}

    def _deny_scenes(self, s: State) -> int:
        scenes = self._scenes(s)
        self.st["denied"] += [i for sc in scenes for i in [*sc["photos"], *sc["dense"]] if i not in self.st["denied"]]
        self.run.save()
        return len(scenes)

    def _deny(self) -> int:
        hits = self.run.matches()
        self.st["denied"] += hits
        self.run.save()
        return len(hits)

    def _zone_todo(self, s: State) -> str | None:
        try:
            photos = self.finder.resolve(s["call"]["args"]["candidates"], s["defs"], s["zones"])
        except (KeyError, TypeError, ValueError):
            return None  # 잘못된 인자는 tool 단계가 오류로 답한다
        return next((c for c in self.finder.cameras(photos) if c not in s["zones"]), None)

    def _set_zone(self, s: State, cam: str, z: dict) -> dict:
        self.st["zones_chosen"][cam] = z
        self.run.save()
        return {"zones": s["zones"] | {cam: z}}

    def finish(self, s: State) -> dict:
        self.st["status"] = s["status"]
        self.run.save()
        self.write(self.st)
        return {}

    # 단계 잇기

    def _ask_or(self, nxt):
        """사람에게 물을 것이 있으면 human, 끝났으면 finish, 아니면 nxt."""

        def route(s: State) -> str:
            if s.get("question"):
                return "human"
            if s.get("status"):
                return "finish"
            return nxt(s) if callable(nxt) else nxt

        return route

    def _after_pick(self, s: State) -> str:
        c = s.get("call")
        if not c:
            last = next(m for m in reversed(s["messages"]) if isinstance(m, AIMessage))
            done = {m.tool_call_id for m in s["messages"] if isinstance(m, ToolMessage)}
            left = [x for x in [*last.tool_calls, *last.invalid_tool_calls] if x["id"] not in done]
            return "pick" if left else "think"
        return {"judge": "prepare", "ask_user": "user", "find_in_zone": "zone"}.get(c["name"], "tool")

    def _after_wait(self, s: State) -> str:
        return "show" if self._is_dense(self.st["chunks"][-1]) else "review"

    def _after_maybe(self, s: State) -> str:
        if not self.run.matches(MAYBE):
            return "report"
        return "wait" if any(sc["dense"] for sc in self._scenes(s)) else "show"

    def build(self, checkpointer):
        g = StateGraph(State)
        for n in ("think", "pick", "tool", "zone_choose", "user", "prepare", "gate", "send", "wait", "resend",
                  "review", "maybe", "show", "report", "human", "finish"):
            g.add_node(n, getattr(self, n))
        g.add_node("zone", lambda s: {})
        g.add_node("resend_mark", lambda s: {"call": {k: v for k, v in s["call"].items() if k != "resend"}})
        g.add_node("skip_failed", self._skip_failed)
        g.add_edge(START, "think")
        g.add_conditional_edges("think", self._ask_or("pick"))
        g.add_conditional_edges("pick", self._after_pick)
        g.add_edge("tool", "pick")
        g.add_conditional_edges("zone", lambda s: "zone_choose" if self._zone_todo(s) else "tool")
        g.add_conditional_edges("zone_choose", self._ask_or("zone"))
        g.add_conditional_edges("user", self._ask_or("pick"))
        g.add_conditional_edges("prepare", lambda s: "gate" if s.get("call") else "pick")
        g.add_conditional_edges("gate", self._ask_or(lambda s: "send" if self._next(s) else "maybe"))
        g.add_edge("send", "wait")
        g.add_conditional_edges("wait", self._ask_or(self._after_wait))
        g.add_edge("resend_mark", "resend")
        g.add_edge("resend", "wait")
        g.add_conditional_edges("skip_failed", self._after_wait)
        g.add_conditional_edges("review", self._ask_or(lambda s: "gate" if s["queue"] else "maybe"))
        g.add_conditional_edges("maybe", self._ask_or(self._after_maybe))
        g.add_edge("show", "human")
        g.add_conditional_edges("report", self._ask_or("think"))
        g.add_conditional_edges("human", self.after_human)
        g.add_edge("finish", END)
        return g.compile(checkpointer=checkpointer)

    def _skip_failed(self, s: State) -> dict:
        self.st["chunks"][-1]["handled"] = True
        self.run.save()
        return {"call": {k: v for k, v in s["call"].items() if k != "skip"}}


class RankSearch(AgentSearch):
    """정렬 검색(--rank, cctv/rank.py): terra가 한 번 조건·가중치·구역을 답하고, 묶음 순서대로 판단한다.

    clip(cctv/clip_rank.ClipRanker)을 주면 트랙·화면 전체·차분 CLIP 점수 줄과 기존 조건 점수 줄을
    번갈아 5장씩 본 순서를 30장씩 자른 것이 묶음이다. 색인이 없거나 예전 검색(답에 순서가 없음)을
    이어 할 때는 기존 조건 점수가 같은 사진끼리 묶는다.

    판단 단계(gate → send → wait → review → maybe → show)는 에이전트 검색과 같다. 에이전트의 judge 호출
    자리에 점수 묶음이 들어가서, 30장 나누기·다시 보기·이어 하기 기록이 묶음마다 따로 남는다.
    묶음을 다 보고 다시 볼 장면도 없으면(또는 사람이 "없다"면) 다음 묶음으로 내려간다.
    중간에 조건을 고치지 않는다. 구역 고르기는 조건 받기와 같은 호출에서 한다.
    """

    SKIP = "이 묶음은 건너뛰기"

    def __init__(self, llm, finder: Finder, run: BatchRun, write, zones_dir: Path, clip=None):
        super().__init__(None, llm, finder, run, write, zones_dir)
        self._tiers = None
        self.clip = clip

    def plan(self, s: State) -> dict:
        """terra 한 번(글만). 이어 할 때는 저장한 답을 쓴다."""
        if not self.st.get("plan"):
            cams = self.finder.cameras(self.finder.photos)
            before = dict(self.zone_llm.usage)
            plan = plan_rank(self.zone_llm, s["prompt"], {c: self.finder.zone_files[c] for c in cams})
            u, used = self.st["usage"]["plan"], self.zone_llm.usage_since(before)
            u["calls"] += used["calls"]
            u["prompt_tokens"] += used["prompt_tokens"]
            u["completion_tokens"] += used["completion_tokens"]
            self.st["plan"] = plan
            subject = plan["subject"] or s["prompt"]
            self.st["query"] = {"targets": [], "question": s["prompt"], "subject": subject, "attributes": plan["attributes"]}
            self.run.save()
        return {"zones_raw": self.st["plan"]["zones"]}

    def zones(self, s: State) -> dict:
        """카메라 하나씩: 헷갈리면 사람에게 묻고, 아니면 terra가 고른 대로 둔다."""
        cam = self._zone_next(s)
        raw = s["zones_raw"][cam]
        if raw["unsure"]:
            q = rank_zone_question(raw, cam, s["prompt"], self.finder.zone_files[cam], self.zones_dir)
            return {"question": {"kind": "zone", "camera": cam, **q}}
        return self._set_zone(s, cam, {**raw, "by": "model"})

    def report(self, s: State) -> dict:
        """다음 점수 묶음. 이미 판단한 사진은 뺀다. 남은 묶음이 없으면 못 찾은 것으로 끝낸다."""
        sent = self._sent()
        if self.run.limit and len(sent) >= self.run.limit:
            return {"status": "limit"}
        ts = self._tier_list(s)
        k = -1 if s.get("tier") is None else s["tier"]
        while (k := k + 1) < len(ts):
            score, photos = ts[k]
            queue = [[p[0], self.finder.grid(p)] for p in photos if self.finder.grid(p) not in sent]
            if queue:
                label = f"점수 {score}점" if isinstance(score, int) else f"보는 순서 {score}"
                why = f"({label} 묶음, {k + 1}/{len(ts)}번째)"
                call = {"id": f"t{k}", "name": "judge", "args": {"reason": why}}
                self.run.log(f"{k + 1}번째 묶음: {label}, {len(queue)}장")
                return {"tier": k, "queue": queue, "part": 0, "sent": 0, "denied": 0, "call": call}
        return {"status": "not_found"}

    def human(self, s: State) -> dict:
        q = s["question"]
        if q["kind"] == "budget":
            a = interrupt(_payload(q))
            if a[0] == 1:  # 이 묶음은 보내지 않고 다음 묶음으로
                return {"question": None, "queue": []}
            if a[0] == 2:
                return {"question": None, "status": "stopped"}
            return {"question": None, "budget_until": len(self._sent()) + self._budget(s)}
        if q["kind"] == "zone":  # 선택지에 겹친 쌍이 더 있다
            a = interrupt(_payload(q))
            cam = q["camera"]
            return {"question": None, **self._set_zone(s, cam, zones_by_answer(s["zones_raw"][cam], self.finder.zone_files[cam], a))}
        return super().human(s)

    def after_human(self, s: State) -> str:
        if s.get("status"):
            return "finish"
        if s.get("tier") is None:
            return "zones" if self._zone_next(s) else "report"
        c = s.get("call") or {}
        if c.get("resend"):
            return "resend_mark"
        if c.get("skip"):
            return "skip_failed"
        if not s.get("queue"):
            return "maybe" if s.get("sent") else "report"
        return "gate"

    def tier_summary(self, s: State) -> list[tuple[int | str, int]]:
        """[(점수 또는 보는 순서 안 자리, 장수)]. 보여 주기용."""
        return [(score, len(ps)) for score, ps in self._tier_list(s)]

    def _tier_list(self, s: State) -> list:
        if self._tiers is None:
            plan = self.st["plan"]
            rank = scores(self.finder, plan, s["zones"])
            got = None
            if self.clip is not None and plan.get("order"):
                phrase = plan.get("phrase") or s["prompt"]
                got = self.clip.blocks(self.finder, {**plan, "phrase": phrase}, rank)
                if got is not None:
                    self.run.log(f"보는 순서 {'→'.join(plan['order'])}, 5장씩 번갈아, 문구 \"{phrase}\"")
            self._tiers = got if got is not None else tiers(self.finder, rank)
        return self._tiers

    def _zone_next(self, s: State) -> str | None:
        return next((c for c in s["zones_raw"] if c not in s["zones"]), None)

    def build(self, checkpointer):
        g = StateGraph(State)
        for n in ("plan", "zones", "report", "gate", "send", "wait", "resend", "review", "maybe", "show", "human", "finish"):
            g.add_node(n, getattr(self, n))
        g.add_node("resend_mark", lambda s: {"call": {k: v for k, v in s["call"].items() if k != "resend"}})
        g.add_node("skip_failed", self._skip_failed)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", lambda s: "zones" if self._zone_next(s) else "report")
        g.add_conditional_edges("zones", self._ask_or(lambda s: "zones" if self._zone_next(s) else "report"))
        g.add_conditional_edges("report", self._ask_or("gate"))
        g.add_conditional_edges("gate", self._ask_or(lambda s: "send" if self._next(s) else "maybe"))
        g.add_edge("send", "wait")
        g.add_conditional_edges("wait", self._ask_or(self._after_wait))
        g.add_edge("resend_mark", "resend")
        g.add_edge("resend", "wait")
        g.add_conditional_edges("skip_failed", self._after_wait)
        g.add_conditional_edges("review", self._ask_or(lambda s: "gate" if s["queue"] else "maybe"))
        g.add_conditional_edges("maybe", self._ask_or(self._after_maybe))
        g.add_edge("show", "human")
        g.add_conditional_edges("human", self.after_human)
        g.add_edge("finish", END)
        return g.compile(checkpointer=checkpointer)


def _payload(q: dict) -> dict:
    """사람에게 넘기는 질문. data에는 질문 종류와 화면에 보여 줄 것(카메라, 사진 번호)을 담는다."""
    data = {"kind": q["kind"], **({"camera": q["camera"]} if "camera" in q else {}), **q.get("data", {})}
    return {**{k: q[k] for k in ("text", "options", "multi", "default")}, "data": data}


def new_rank_state(prompt: str, model: str, threshold: float) -> dict:
    """정렬 검색 상태. 에이전트 검색 상태에 rank 표시와 terra의 답(plan)을 더한다."""
    return new_state(prompt, model, threshold) | {"rank": True, "plan": None}


def _minus(span: list[float], seen: list) -> list[tuple[float, float]]:
    """span에서 seen과 겹치는 시간을 뺀 나머지."""
    out = [tuple(span)]
    for a, b in seen:
        out = [x for s, e in out for x in ((s, min(e, a)), (max(s, b), e)) if x[1] > x[0]]
    return out


def first_message(prompt: str, history: list[str], defs: dict) -> HumanMessage:
    text = f"Request: {prompt}"
    if history:
        ids = json.dumps(defs, ensure_ascii=False)
        text += "\n\nWhat has been done so far:\n- " + "\n- ".join(history) + f"\n\nCandidate ids: {ids}"
    return HumanMessage(text)


def make_chat(model: str):
    """terra는 추론과 툴을 responses 주소에서만 함께 쓴다. OpenAI 쪽에는 저장하지 않는다."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model, use_responses_api=True, store=False, include=["reasoning.encrypted_content"],
        max_tokens=1500, timeout=120, max_retries=2,
    ).bind_tools(TOOLS)


def new_state(prompt: str, model: str, threshold: float) -> dict:
    """사진 판단 상태. 예전 .batch.json과 같은 형식에 agent, judge(판단 방식), photos(사진 방식) 표시를 더한다.
    photos가 없는 예전 상태는 미리 만든 격자로 이어 간다."""
    zero = {"prompt_tokens": 0, "completion_tokens": 0}
    return {
        "agent": True, "judge": "live", "photos": "sheet", "prompt": prompt, "model": model, "threshold": threshold,
        "query": {"targets": [], "question": prompt, "subject": "", "attributes": []},
        "zones_chosen": {}, "kinds": {}, "items": [], "chunks": [], "answers": {}, "denied": [],
        "status": "running", "usage": {"plan": {"calls": 0, **zero}, "live": dict(zero)},
    }


def run_agent(search: AgentSearch, db: Path, ask) -> dict:
    """처음이면 시작하고, 이미 있으면 멈춘 곳에서 이어 한다. ask(text, options, multi, default) → 번호들."""
    prompt = search.st["prompt"]
    return _run(search, db, ask, {**_FIRST, "prompt": prompt, "messages": [first_message(prompt, [], {})]})


def run_rank(search: "RankSearch", db: Path, ask) -> dict:
    """정렬 검색을 시작하거나 멈춘 곳에서 이어 한다."""
    return _run(search, db, ask, {**_FIRST, "prompt": search.st["prompt"], "tier": None})


_FIRST = {
    "messages": [], "history": [], "defs": {}, "zones_raw": {}, "zones": {}, "thinks": 0, "call": None,
    "queue": [], "part": 0, "sent": 0, "denied": 0, "budget_until": 0, "question": None, "status": "",
}


def _run(search, db: Path, ask, first: dict) -> dict:
    conn = sqlite3.connect(db, check_same_thread=False)
    try:
        app = search.build(SqliteSaver(conn))
        snap = app.get_state(CONFIG)
        with tracing_context(enabled=False):
            if not snap.values:
                app.invoke(first, CONFIG)
            elif snap.next and not snap.interrupts:
                app.invoke(None, CONFIG)
            while (snap := app.get_state(CONFIG)).interrupts:
                q = snap.interrupts[0].value
                answer = ask(q["text"], q["options"], multi=q["multi"], default=q["default"], data=q.get("data"))
                app.invoke(Command(resume=answer), CONFIG)
    finally:
        conn.close()
    return search.st
