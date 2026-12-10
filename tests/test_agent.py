import json
import os
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from test_batch import FakeAPI

from cctv import agent as agent_mod
from cctv.agent import AgentSearch, new_state, run_agent
from cctv.batch import BatchRun, writer
from cctv.tools import Finder
from cctv.track import Track

ZF = {
    "grid": [8, 6],
    "frame_size": [1920, 1080],
    "zones": [
        {"name": "입구", "desc": "", "cells": ["F8"]},
        {"name": "길", "desc": "", "cells": ["A1", "A2"]},
    ],
}
NEAR, PATH, FAR = (1800, 1000, 1900, 1070), (10, 10, 50, 50), (900, 500, 950, 550)


def _t(tmp, n, cls="person", box=NEAR, moved=True, group=1, light=False, k=1):
    tid = f"v-000-{n}"
    gs = [str(tmp / f"{tid}-{i}.jpg") for i in range(k)]
    for g in gs:
        Path(g).write_bytes(b"i")
    return Track(tid, cls, 0.9, 0.0, 1000.0, moved, "", 10, group=group, light=light, grids=gs,
                 boxes=[(0.0, *box), (200.0, *box)], windows=[(0.0, 1000.0)] * k)


def call(name, _id, **args):
    return {"name": name, "args": args, "id": _id, "type": "tool_call"}


def judge(_id, *cands):
    return call("judge", _id, candidates=list(cands), subject="사람", attributes=["서 있다"], reason="r")


def objects(_id, *classes, **kw):
    return call("find_objects", _id, classes=list(classes), **kw)


class Chat:
    def __init__(self, turns):
        self.turns, self.seen = list(turns), []

    def invoke(self, msgs):
        self.seen.append(msgs)
        # 답하지 않은 툴 호출을 남긴 채 다시 부르면 실제 API는 거부한다
        ids = [c["id"] for m in msgs if isinstance(m, AIMessage) for c in m.tool_calls]
        assert sorted(ids) == sorted(m.tool_call_id for m in msgs if isinstance(m, ToolMessage))
        t = self.turns.pop(0)
        if isinstance(t, str):
            return AIMessage(t)
        return AIMessage("", tool_calls=t if isinstance(t, list) else [t],
                         usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12})


class ZoneLLM:
    def __init__(self, unsure=False):
        self.calls, self.unsure = 0, unsure

    def json(self, m, schema, max_tokens):
        self.calls += 1
        return {"main": ["입구"], "path": ["길"], "all": False, "place_matters": True,
                "confident": not self.unsure, "reason": "r"}


class Env:
    def __init__(self, tmp, tracks, turns, scores=None, answers=(), zone=None, **kw):
        self.tmp, self.tracks, self.kw = tmp, tracks, kw
        self.api, self.zone, self.chat = FakeAPI(scores or {}), zone or ZoneLLM(), Chat(turns)
        self.answers, self.asked = list(answers), []
        self.st_path = tmp / "s.batch.json"
        self.state = new_state("사람 찾기", "m", 0.5)
        del self.state["judge"]  # 예전 Batch 상태. 일반 API는 test_live.py
        self.state["usage"]["batch"] = self.state["usage"].pop("live")

    def build(self):
        run = BatchRun(self.api, self.state, self.st_path, None, log=lambda *a: None, poll_s=0, **self.kw)
        f = Finder(self.tracks, {"CAM": ZF}, {"v": "CAM"}, self.tmp)
        return AgentSearch(self.chat, self.zone, f, run, writer(self.tracks, self.tmp / "r.json"), self.tmp)

    def ask(self, text, options, multi=False, default=None, data=None):
        self.asked.append(text)
        return [self.answers.pop(0)]

    def go(self):
        return run_agent(self.build(), self.tmp / "s.sqlite", self.ask)

    def restart(self):
        self.state = json.loads(self.st_path.read_text())

    def tool_replies(self):
        return [json.loads(m.content) for m in self.chat.seen[-1] if isinstance(m, ToolMessage)]


def test_only_the_human_decides_found(tmp_path):
    e = Env(tmp_path, [_t(tmp_path, 1), _t(tmp_path, 2, "car")],
            [objects("a", "person"), judge("b", "c1")], {"0": 80}, [0])
    st = e.go()
    assert st["status"] == "found" and len(st["answers"]) == 1 and "찾았" not in e.asked[0]
    assert st["query"]["subject"] == "사람" and st["query"]["attributes"] == ["서 있다"]
    assert st["usage"]["plan"] == {"calls": 2, "prompt_tokens": 20, "completion_tokens": 4}


def test_not_found_goes_back_to_agent_with_text_and_never_sends_twice(tmp_path):
    e = Env(tmp_path, [_t(tmp_path, 1), _t(tmp_path, 2, "car")],
            [objects("a", "person"), judge("b", "c1"), objects("c", "person", "car"), judge("d", "c2")],
            {"0": 80}, [1])
    st = e.go()
    assert st["status"] == "not_found" and len(st["items"]) == 2 and len({i[1] for i in st["items"]}) == 2
    second = e.chat.seen[2]
    assert len(second) == 2 and "not found" in second[1].content and "rejected 1" in second[1].content


def test_already_judged_is_an_error_and_unjudged_is_kept(tmp_path):
    e = Env(tmp_path, [_t(tmp_path, 1), _t(tmp_path, 2, "car")],
            [objects("a", "person"), judge("b", "c1"), judge("c", "c1"), "끝"], answers=[1])
    st = e.go()
    assert st["status"] == "stopped" and len(st["items"]) == 1
    assert "not_yet_judged" in json.dumps(e.tool_replies()) and "에이전트: 끝" in e.asked[0]


def test_asks_before_passing_the_limit_and_can_decline(tmp_path):
    ts = [_t(tmp_path, i) for i in range(3)]
    e = Env(tmp_path, ts, [objects("a", "person"), judge("b", "c1"), "x"], answers=[1, 1], auto_limit=2)
    st = e.go()
    assert "3장을 더 보낼까요" in e.asked[0] and not st["items"] and st["status"] == "stopped"
    e = Env(tmp_path / "b", ts, [objects("a", "person"), judge("b", "c1")], answers=[2], auto_limit=2)
    e.tmp.mkdir()
    assert e.go()["status"] == "stopped" and not e.api.created


def test_chunks_and_hard_limit(tmp_path):
    ts = [_t(tmp_path, i) for i in range(5)]
    e = Env(tmp_path, ts, [objects("a", "person"), judge("b", "c1")], chunk=2, limit=3)
    st = e.go()
    assert st["status"] == "limit" and [len(c["idx"]) for c in st["chunks"]] == [2, 1]


def test_zone_is_chosen_once_and_unsure_must_ask(tmp_path):
    ts = [_t(tmp_path, 1), _t(tmp_path, 2, box=PATH), _t(tmp_path, 3, box=FAR)]
    zone = ZoneLLM(unsure=True)
    e = Env(tmp_path, ts, [
        [objects("a", "person"), call("find_in_zone", "z", candidates="c1", part="main"),
         call("find_in_zone", "y", candidates="c1", part="path")], judge("b", "c2"), "x"], answers=[0, 1], zone=zone)
    st = e.go()
    assert zone.calls == 1 and "어느 구역" in e.asked[0] and st["zones_chosen"]["CAM"]["by"] == "human"
    assert [i[0] for i in st["items"]] == ["v-000-1"]
    e = Env(tmp_path / "c", ts, [[objects("a", "person"), call("find_in_zone", "z", candidates="c1", part="path")],
                                judge("b", "c2"), "x"], answers=[1])
    e.tmp.mkdir()
    assert [i[0] for i in e.go()["items"]] == ["v-000-2"] and len(e.asked) == 1


def test_think_limit_asks(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_mod, "MAX_THINK", 2)
    e = Env(tmp_path, [_t(tmp_path, 1)], [objects("a", "person"), objects("b", "person")], answers=[1])
    assert e.go()["status"] == "stopped" and "2번 안에" in e.asked[0] and len(e.chat.seen) == 2


def test_bad_arguments_get_an_error_reply(tmp_path):
    e = Env(tmp_path, [_t(tmp_path, 1)], [
        [objects("a", "sofa"), judge("b", "c9"), call("find_in_zone", "c", candidates="c9", part="main"),
         call("nope", "d"), call("ask_user", "e", question="q", options=["하나"])], "x"], answers=[1])
    e.go()
    assert len(e.tool_replies()) == 5 and all("error" in r for r in e.tool_replies())


def test_ask_user_answer_reaches_agent_with_other_calls_pending(tmp_path):
    e = Env(tmp_path, [_t(tmp_path, 1)], [
        [call("ask_user", "a", question="어느 것?", options=["가", "나"]), objects("b", "person")], "x"], answers=[1, 1])
    e.go()
    assert e.tool_replies()[0] == {"answer": ["나"]} and e.tool_replies()[1]["photos"] == 1


def test_failed_photos_are_resent_only_when_told(tmp_path):
    turns = [objects("a", "person"), judge("b", "c1")]
    e = Env(tmp_path, [_t(tmp_path, 1)], turns, {"0": None}, [0, 1])
    e.go()
    assert len(e.api.created) == 2 and len(e.asked) == 2
    e = Env(tmp_path / "b", [_t(tmp_path, 1)], turns, {"0": None}, [1])
    e.tmp.mkdir()
    e.go()
    assert len(e.api.created) == 1


class Off(Exception):
    pass


def test_resume_while_waiting_for_human(tmp_path):
    e = Env(tmp_path, [_t(tmp_path, 1)], [objects("a", "person"), judge("b", "c1")], {"0": 80}, [0])
    ok, e.ask = e.ask, lambda *a, **k: (_ for _ in ()).throw(Off())
    with pytest.raises(Off):
        e.go()
    e.restart()
    e.ask = ok
    assert e.go()["status"] == "found" and len(e.api.created) == 1 and len(e.chat.seen) == 2


@pytest.mark.parametrize("when", ["before_create", "after_create", "waiting"])
def test_resume_when_killed_while_sending(tmp_path, when):
    e = Env(tmp_path, [_t(tmp_path, 1)], [objects("a", "person"), judge("b", "c1")], {"0": 80}, [0])
    real, get = e.api.batches.create, e.api.batches.retrieve

    def dead(**kw):
        if when == "after_create":
            real(**kw)
        raise Off

    def dead_get(i):
        raise Off

    if when == "waiting":
        e.api.batches.retrieve = dead_get
    else:
        e.api.batches.create = dead
    with pytest.raises(Off):
        e.go()
    e.restart()
    e.api.batches.create, e.api.batches.retrieve = real, get
    st = e.go()
    assert st["status"] == "found" and len(e.api.created) == 1 and len(st["items"]) == 1 and len(e.chat.seen) == 2


def test_finished_search_is_not_run_again(tmp_path):
    e = Env(tmp_path, [_t(tmp_path, 1)], [objects("a", "person"), judge("b", "c1")])
    assert e.go()["status"] == "not_found"
    e.restart()
    assert e.go()["status"] == "not_found" and len(e.chat.seen) == 2


def test_tools_find(tmp_path):
    ts = [_t(tmp_path, 1, k=2), _t(tmp_path, 2, moved=False, box=FAR), _t(tmp_path, 3, "", group=3),
          _t(tmp_path, 4, "", group=3, light=True)]
    (tmp_path / "v.json").write_text(json.dumps({"samples": [[0.0, [["car", 0.9, 1850, 990, 1910, 1075, True]]]]}))
    f = Finder(ts, {}, {}, tmp_path)
    n = lambda tool, **a: {t for t, _ in f.find(tool, a, {}, {})}
    assert len(f.find("find_objects", {"classes": ["person"]}, {}, {})) == 3
    assert n("find_objects", classes=["person"], near=["car"]) == {"v-000-1"}
    assert n("find_objects", classes=["person"], moving="still") == {"v-000-2"}
    assert n("find_motion", kind="motion") == {"v-000-3"} and n("find_motion", kind="light") == {"v-000-4"}
    with pytest.raises(ValueError):
        f.find("find_in_zone", {"candidates": "c1", "part": "main"}, {}, {})


def test_order_does_not_depend_on_set_order(tmp_path):
    ts = [_t(tmp_path, n) for n in (3, 1, 2)]  # 정렬 기준이 모두 같은 후보들
    f = Finder(ts, {}, {}, tmp_path)
    want = [("v-000-1", 0), ("v-000-2", 0), ("v-000-3", 0)]
    # 집합을 꺼내는 순서는 실행마다 다르므로, 그 순서를 직접 바꿔 넣어 본다
    assert f.ordered(want[::-1]) == f.ordered([want[1], want[0], want[2]]) == want


def test_nothing_is_stored_or_traced(monkeypatch):
    from langsmith.utils import tracing_is_enabled

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    b = agent_mod.make_chat("gpt-6.1-terra").bound
    assert b.store is False and b.use_responses_api
    assert os.environ["LANGSMITH_TRACING"] == "false" and not tracing_is_enabled()
