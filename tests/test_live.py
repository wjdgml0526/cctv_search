import base64
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest
from openai import AuthenticationError, BadRequestError
from test_agent import Env, _t, judge, objects

from cctv.agent import AgentSearch, new_state
from cctv.batch import BatchRun, writer
from cctv.live import LiveRun
from cctv.tools import Finder
from scripts import search_run


def err(cls, code):
    req = httpx.Request("POST", "http://x")
    return cls("e", response=httpx.Response(code, request=req), body=None)


class FakeLive:
    """보낸 순서(0부터)의 점수로 답한다. 값이 오류면 던진다."""

    def __init__(self, scores=None, delay=0.0):
        self.scores, self.delay, self.sent, self.now, self.peak = scores or {}, delay, [], 0, 0
        self.lock = threading.Lock()
        self.chat = NS(completions=NS(create=self._create))

    def with_options(self, **kw):
        return self

    def _create(self, **body):
        photo = body["messages"][1]["content"][0]["image_url"]["url"]
        with self.lock:
            n = len(self.sent)
            self.sent.append(photo)
            self.now += 1
            self.peak = max(self.peak, self.now)
        time.sleep(self.delay)
        with self.lock:
            self.now -= 1
        s = self.scores.get(n, 0)
        if isinstance(s, BaseException):
            raise s
        ans = {"subject": "yes", "attributes": [], "score": s, "reason": "r"}
        return NS(model_dump=lambda: {"choices": [{"message": {"content": json.dumps(ans)}}],
                                      "usage": {"prompt_tokens": 10, "completion_tokens": 2}})


class LiveEnv(Env):
    def __init__(self, tmp, n, scores=None, answers=(), delay=0.0, turns=None, **kw):
        tmp.mkdir(exist_ok=True)
        ts = [_t(tmp, i) for i in range(n)]
        for i, t in enumerate(ts):
            Path(t.grids[0]).write_bytes(b"%03d" % i)
        super().__init__(tmp, ts, turns or [objects("a", "person"), judge("b", "c1")], answers=answers, **kw)
        self.state, self.st_path = new_state("사람 찾기", "m", 0.5), tmp / "s.state.json"
        self.api = FakeLive(scores, delay)

    def build(self):
        run = LiveRun(self.api, self.state, self.st_path, None, log=lambda *a: None, **self.kw)
        f = Finder(self.tracks, {}, {}, self.tmp)
        return AgentSearch(self.chat, self.zone, f, run, writer(self.tracks, self.tmp / "r.json"), self.tmp)


def test_sends_in_order_with_at_most_workers_at_once(tmp_path):
    e = LiveEnv(tmp_path, 20, delay=0.02)
    st = e.go()
    assert st["status"] == "not_found" and e.api.peak == 8 and len(set(e.api.sent)) == 20
    e = LiveEnv(tmp_path / "b", 12, workers=1)
    e.go()
    assert [base64.b64decode(u.split(",")[1]) for u in e.api.sent] == [Path(it[1]).read_bytes() for it in e.state["items"]]
    assert e.state["usage"]["live"] == {"prompt_tokens": 120, "completion_tokens": 24}
    assert json.loads((e.tmp / "r.json").read_text())["judge_mode"] == "live"


def test_default_group_is_30_and_found_stops(tmp_path):
    e = LiveEnv(tmp_path, 70, {3: 80, 5: 60}, [0])
    st = e.go()
    assert st["status"] == "found" and len(e.api.sent) == 30 and len(e.asked) == 1 and "2장이 기준값" in e.asked[0]


def test_denied_goes_on_without_asking_again(tmp_path):
    e = LiveEnv(tmp_path, 70, {3: 80}, [1])
    assert e.go()["status"] == "not_found" and len(e.api.sent) == 70 and len(e.asked) == 1


def test_stop_error_saves_others_and_resume_sends_only_the_rest(tmp_path):
    e = LiveEnv(tmp_path, 10, {4: err(AuthenticationError, 401)}, workers=1)
    with pytest.raises(AuthenticationError):
        e.go()
    e.restart()
    assert len(e.state["answers"]) == 4 and len(e.api.sent) == 5
    st = e.go()
    assert st["status"] == "not_found" and len(e.api.sent) == 11 and len(st["items"]) == 10 and len(e.chat.seen) == 2


def test_in_flight_answers_are_kept_when_stopping(tmp_path):
    e = LiveEnv(tmp_path, 20, {0: err(AuthenticationError, 401)}, delay=0.02)
    with pytest.raises(AuthenticationError):
        e.go()
    e.restart()
    assert len(e.state["answers"]) == len(e.api.sent) - 1 < 19


def test_killed_while_saving_resends_only_unsaved(tmp_path):
    e = LiveEnv(tmp_path, 6, {3: KeyboardInterrupt()}, workers=1)
    with pytest.raises(KeyboardInterrupt):
        e.go()
    e.restart()
    assert len(e.state["answers"]) == 3
    st = e.go()
    assert len(st["answers"]) == 6 and len(e.api.sent) == 7


@pytest.mark.parametrize("answer,sent", [(0, 4), (1, 3)])
def test_photo_failure_is_resent_only_when_told(tmp_path, answer, sent):
    e = LiveEnv(tmp_path, 3, {1: err(BadRequestError, 400)}, [answer], workers=1)
    st = e.go()
    assert len(e.api.sent) == sent and "1장이 실패" in e.asked[0]
    assert sum("error" in a for a in st["answers"].values()) == answer


def test_budget_is_asked_once_per_auto_limit_at_live_price(tmp_path):
    e = LiveEnv(tmp_path, 100, answers=[0, 0, 0], auto_limit=30, chunk=10)
    assert e.go()["status"] == "not_found" and len(e.asked) == 3
    assert "30장을 더" in e.asked[0] and "0.05달러" in e.asked[0] and "10장을 더" in e.asked[2]
    e = LiveEnv(tmp_path / "b", 100, answers=[2], auto_limit=30, chunk=10)
    assert e.go()["status"] == "stopped" and len(e.api.sent) == 30


@pytest.mark.parametrize("judge_mode,cls", [("live", LiveRun), (None, BatchRun)])
def test_resume_picks_the_runner_of_the_state(tmp_path, monkeypatch, judge_mode, cls):
    state = new_state("p", "m", 0.5) | {"limit": 0, "zones_dir": None, "tracks_files": []}
    if not judge_mode:
        del state["judge"]
        state["usage"]["batch"] = state["usage"].pop("live")
    path = tmp_path / ("s.state.json" if judge_mode else "s.batch.json")
    path.write_text(json.dumps(state))
    seen = {}

    def fake(search, db, ask):
        seen.update(run=search.run, db=db)
        return search.st

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setattr("cctv.agent.run_agent", fake)
    search_run.resume_batch(path, 5)
    assert type(seen["run"]) is cls and seen["db"] == tmp_path / "s.sqlite" and sys.modules["cctv.live"]
