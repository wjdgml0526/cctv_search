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

from cctv.action import ActionGrids, Spacing
from cctv.agent import AgentSearch, _minus, new_state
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


def test_maybe_photos_are_shown_in_score_order_after_all_are_judged(tmp_path):
    e = LiveEnv(tmp_path, 40, {2: 40, 5: 45, 7: 39, 35: 48}, [0], workers=1)
    assert e.go()["status"] == "found" and len(e.api.sent) == 40 and len(e.asked) == 1 and "3개" in e.asked[0]
    md = (tmp_path / "r.maybe.md").read_text()
    assert [md.index(f"p=0.{x}") for x in (48, 45, 40)] == sorted(md.index(f"p=0.{x}") for x in (48, 45, 40))
    assert "0.39" not in md


def test_maybe_denied_is_not_asked_again_and_agent_goes_on(tmp_path):
    turns = [objects("a", "person"), judge("b", "c1"), objects("c", "car"), judge("d", "c2"), "끝"]
    e = LiveEnv(tmp_path, 3, {0: 45}, [1, 1], turns=turns)
    for t in e.tracks[2:]:
        t.cls = "car"
    st = e.go()
    assert st["status"] == "not_found" and len(e.api.sent) == 3 and len(e.asked) == 1 and len(e.chat.seen) == 4
    assert "rejected 1" in e.chat.seen[2][1].content


def test_maybe_is_asked_at_limit_and_after_denied_hits(tmp_path):
    e = LiveEnv(tmp_path, 10, {0: 45, 1: 80}, [1, 1], limit=4, workers=1)
    assert e.go()["status"] == "limit" and len(e.asked) == 2 and len(e.api.sent) == 4
    e = LiveEnv(tmp_path / "b", 10, {0: 45}, [2], limit=4)
    assert e.go()["status"] == "stopped" and len(e.asked) == 1


def test_resume_while_maybe_is_asked(tmp_path):
    e = LiveEnv(tmp_path, 3, {0: 45}, [0])
    ok, e.ask = e.ask, lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        e.go()
    e.restart()
    e.ask = ok
    assert e.go()["status"] == "found" and len(e.api.sent) == 3


@pytest.fixture
def dense(monkeypatch, tmp_path):
    """촘촘한 사진을 영상 없이 만든다. 만든 경로들을 돌려준다."""
    made = []

    def prepare(self, paths):
        for p in paths:
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            Path(p).write_bytes(b"dense")
            made.append(p)

    monkeypatch.setattr("cctv.action.OUT_DIR", tmp_path / "dense")
    monkeypatch.setattr(ActionGrids, "prepare", prepare)
    return made


def test_dense_is_sent_without_asking_and_sorted_by_new_score(tmp_path, dense):
    e = LiveEnv(tmp_path, 3, {0: 48, 1: 40, 2: 10, 3: 5, 4: 95}, [0], workers=1)
    st = e.go()
    assert st["status"] == "found" and len(dense) == 2 and len(e.api.sent) == 5 and len(e.asked) == 1
    md = (tmp_path / "r.maybe.md").read_text()
    order = [md.index(x) for x in ("p=0.95", "p=0.40", "p=0.05", "p=0.48")]  # 내려간 장면도 뒤에 남는다
    assert order == sorted(order)


def test_dense_denied_is_not_seen_again_and_not_counted(tmp_path, dense):
    turns = [objects("a", "person"), judge("b", "c1"), objects("c", "car"), judge("d", "c2")]
    e = LiveEnv(tmp_path, 3, {0: 45, 1: 45, 2: 90}, [1], turns=turns, workers=1)
    e.tracks[1].cls = e.tracks[2].cls = "car"
    e.answers = [1, 1]
    st = e.go()
    assert st["status"] == "not_found" and len(dense) == 1  # 0번 장면만 다시 봤다
    assert len(e.asked) == 2 and "기준값 이상" in e.asked[1]
    assert "2 photos are not judged" in e.chat.seen[2][1].content and "rejected 1" in e.chat.seen[2][1].content


def test_dense_at_limit_is_not_counted_in_limit(tmp_path, dense):
    e = LiveEnv(tmp_path, 5, {0: 45}, [1], limit=2)
    st = e.go()
    assert st["status"] == "limit" and len(e.api.sent) == 3


def test_resume_while_dense_is_sent(tmp_path, dense):
    e = LiveEnv(tmp_path, 3, {0: 45, 1: 45, 4: err(AuthenticationError, 401), 5: 90}, [0], workers=1)
    with pytest.raises(AuthenticationError):
        e.go()
    e.restart()
    st = e.go()
    assert st["status"] == "found" and len(e.api.sent) == 6 and len(dense) == 2 and len(st["scenes"]) == 2


def test_dense_failure_asks_then_shows(tmp_path, dense):
    e = LiveEnv(tmp_path, 1, {0: 45, 1: err(BadRequestError, 400), 2: 95}, [0, 0])
    assert e.go()["status"] == "found" and "실패" in e.asked[0] and "0.4점" in e.asked[1] and len(e.api.sent) == 3
    e = LiveEnv(tmp_path / "b", 1, {0: 45, 1: err(BadRequestError, 400)}, [1, 1])
    assert e.go()["status"] == "not_found" and "0.4점" in e.asked[1]


def test_overlapping_photos_of_a_track_become_one_scene(tmp_path, dense):
    e = LiveEnv(tmp_path, 1, {0: 45, 1: 45}, [0], workers=1)
    t = _t(tmp_path, 0, k=2)
    t.windows = [(0.0, 1000.0), (500.0, 1600.0)]
    t.boxes = [(i * 200.0, 0, 0, 9, 9) for i in range(9)]
    e.tracks[:] = [t]
    st = e.go()
    assert len(st["scenes"]) == 1 and st["scenes"][0]["span"] == [0.0, 1600.0] and len(dense) == 2
    assert _minus([0, 10], [(2, 4), (8, 12)]) == [(0, 2), (4, 8)] and _minus([0, 6], [(9, 10)]) == [(0, 6)]


def test_still_objects_are_not_cut_to_three(tmp_path):
    t = _t(tmp_path, 0, moved=False)
    t.boxes = [(i * 200.0, 0, 0, 9, 9) for i in range(31)]
    paths = ActionGrids.for_spans([(t, 0.0, 6000.0)], Spacing(0.2)).by_path
    assert len(paths) == 8


def test_old_batch_search_shows_first_photos_only(tmp_path, dense):
    ts = [_t(tmp_path, 1)]
    e = Env(tmp_path, ts, [objects("a", "person"), judge("b", "c1")], {"0": 45}, [0])
    assert e.go()["status"] == "found" and not dense and "0.4점" in e.asked[0] and len(e.api.created) == 1
