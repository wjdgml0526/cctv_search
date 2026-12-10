import json
from pathlib import Path

import pytest
from test_agent import FAR, NEAR, PATH, ZF, _t
from test_live import FakeLive

from cctv.agent import RankSearch, new_rank_state, run_rank
from cctv.batch import writer
from cctv.live import LiveRun
from cctv.rank import read_plan, scores, tiers
from cctv.tools import Finder
from cctv.zones import zone_pairs

# 통로와 수거장이 B1 칸에서 겹친다
ZO = {
    "grid": [8, 6],
    "frame_size": [1920, 1080],
    "zones": [
        {"name": "통로", "desc": "", "cells": ["A1", "A2", "B1"]},
        {"name": "수거장", "desc": "", "cells": ["B1", "B2"]},
    ],
}
PAIR = "통로 ∩ 수거장"
IN_PAIR, IN_BIN = (10, 200, 50, 250), (250, 200, 300, 250)


def plan_answer(**kw):
    """terra 답 꼴. 기본: 사람 3, 움직임 2, 빛 아님 1, 정지 아님 1, 구역 없음."""
    a = {
        "classes": {"want": ["person"], "weight": 3}, "near": {"want": [], "weight": 0},
        "motion": {"want": True, "weight": 2}, "light": {"want": False, "weight": 1},
        "static": {"want": False, "weight": 1}, "zone_main": {"weight": 0}, "zone_path": {"weight": 0},
        "zones": {"CAM": {"main": ["입구"], "path": ["길"], "confident": True}},
        "subject": "사람", "attributes": ["서 있다"], "reason": "r",
    }
    return a | kw


class PlanLLM:
    def __init__(self, answer):
        self.answer, self.calls, self.usage = answer, 0, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def json(self, messages, schema, max_tokens):
        self.calls += 1
        self.usage = {"calls": self.calls, "prompt_tokens": 10 * self.calls, "completion_tokens": 2 * self.calls}
        assert "요청: 사람 찾기" in messages[1]["content"]
        return self.answer

    def usage_since(self, before):
        return {k: v - before.get(k, 0) for k, v in self.usage.items()}


class RankEnv:
    def __init__(self, tmp, tracks, answer=None, scores=None, answers=(), zones=True, zf=ZF, **kw):
        tmp.mkdir(exist_ok=True)
        for i, t in enumerate(tracks):
            for g in t.grids:
                Path(g).write_bytes(b"%03d" % i)
        self.tmp, self.tracks, self.kw, self.zones, self.zf = tmp, tracks, kw, zones, zf
        self.api, self.llm = FakeLive(scores), PlanLLM(answer or plan_answer())
        self.answers, self.asked, self.data = list(answers), [], []
        self.st_path = tmp / "s.state.json"
        self.state = new_rank_state("사람 찾기", "m", 0.5)

    def build(self):
        run = LiveRun(self.api, self.state, self.st_path, None, log=lambda *a: None, **self.kw)
        zf, cam = ({"CAM": self.zf}, {"v": "CAM"}) if self.zones else ({}, {})
        f = Finder(self.tracks, zf, cam, self.tmp)
        return RankSearch(self.llm, f, run, writer(self.tracks, self.tmp / "r.json"), self.tmp)

    def ask(self, text, options, multi=False, default=None, data=None):
        self.asked.append((text, options))
        self.data.append(data)
        return [self.answers.pop(0)]

    def go(self):
        return run_rank(self.build(), self.tmp / "s.sqlite", self.ask)

    def restart(self):
        self.state = json.loads(self.st_path.read_text())

    def sent_tracks(self):
        return [self.state["items"][int(i)][0] for i in sorted(self.state["answers"], key=int)]


# ---------- terra 답 읽기 ----------


def test_read_plan_clips_weights_and_drops_unknown_names():
    a = plan_answer(classes={"want": ["person", "sofa_x"], "weight": 99}, light={"want": True, "weight": -3},
                    zone_main={"weight": 10}, zones={"CAM": {"main": ["입구", "없는곳"], "path": ["입구", "길"], "confident": True}})
    p = read_plan(a, {"CAM": ZF})
    assert p["classes"] == {"want": ["person"], "weight": 10} and p["light"] == {"want": True, "weight": 0}
    z = p["zones"]["CAM"]
    assert z["zones"] == ["입구"] and z["path"] == ["길"] and not z["all"] and not z["unsure"]
    assert p["subject"] == "사람" and p["attributes"] == ["서 있다"]


def test_read_plan_place_does_not_matter_or_is_unsure():
    p = read_plan(plan_answer(zones={"CAM": {"main": [], "path": [], "confident": False}}), {"CAM": ZF})
    assert p["zones"]["CAM"]["all"] and not p["zones"]["CAM"]["unsure"]  # 구역 가중치 0: 묻지 않는다
    p = read_plan(plan_answer(zone_main={"weight": 5}, zones={"CAM": {"main": ["입구"], "path": [], "confident": False}}), {"CAM": ZF})
    assert p["zones"]["CAM"]["unsure"]
    p = read_plan(plan_answer(zone_main={"weight": 5}, zones={"CAM": {"main": [], "path": ["길"], "confident": True}}), {"CAM": ZF})
    assert p["zones"]["CAM"]["unsure"] and p["zones"]["CAM"]["all"]  # 사건이 난 곳을 못 고르면 묻는다
    assert read_plan({}, {})["classes"] == {"want": [], "weight": 0}


def test_zone_pairs_keep_only_overlapping_pairs():
    assert zone_pairs(ZO) == [{"name": PAIR, "zones": ["통로", "수거장"], "cells": ["B1"]}]
    assert zone_pairs(ZF) == []


def test_read_plan_overlap_alone_is_a_choice():
    a = plan_answer(zone_overlap={"weight": 6}, zones={"CAM": {"main": [], "path": [], "overlap": [PAIR, "없는 쌍"], "confident": True}})
    z = read_plan(a, {"CAM": ZO})["zones"]["CAM"]
    assert z["overlap"] == [PAIR] and z["zones"] == [] and not z["all"] and not z["unsure"]
    z = read_plan(plan_answer(zones={"CAM": {"main": [], "path": [], "overlap": [PAIR]}}), {"CAM": ZO})["zones"]["CAM"]
    assert z["overlap"] == [] and z["all"]  # 장소가 상관없으면 쌍도 버린다


# ---------- 점수와 순서 ----------


def _finder(tmp, ts, zones=True, zf=ZF):
    for t in ts:
        for g in t.grids:
            Path(g).write_bytes(b"i")
    return Finder(ts, {"CAM": zf} if zones else {}, {"v": "CAM"} if zones else {}, tmp)


def test_scores_add_weights_of_met_conditions(tmp_path):
    ts = [_t(tmp_path, 1), _t(tmp_path, 2, group=2), _t(tmp_path, 3, "", group=3), _t(tmp_path, 4, "", group=3, light=True),
          _t(tmp_path, 5, "car", group=1)]
    ts[4].static = True
    f = _finder(tmp_path, ts, zones=False)
    s = scores(f, read_plan(plan_answer(), {}), {})
    by = {tid: v for (tid, _), v in s.items()}
    # 사람 3 + 움직임 2 + 빛 아님 1 + 정지 아님 1
    assert by == {"v-000-1": 7, "v-000-2": 5, "v-000-3": 4, "v-000-4": 1, "v-000-5": 3}


def test_zone_weights_and_light_wanted(tmp_path):
    ts = [_t(tmp_path, 1, box=NEAR), _t(tmp_path, 2, box=PATH), _t(tmp_path, 3, box=FAR), _t(tmp_path, 4, "", group=3, light=True, box=FAR)]
    f = _finder(tmp_path, ts)
    a = plan_answer(zone_main={"weight": 10}, zone_path={"weight": 4})
    p = read_plan(a, {"CAM": ZF})
    by = {tid: v for (tid, _), v in scores(f, p, p["zones"]).items()}
    assert by["v-000-1"] == 7 + 10 and by["v-000-2"] == 7 + 4 and by["v-000-3"] == 7
    p = read_plan(plan_answer(classes={"want": [], "weight": 0}, light={"want": True, "weight": 5}), {"CAM": ZF})
    by = {tid: v for (tid, _), v in scores(f, p, p["zones"]).items()}
    assert max(by, key=by.get) == "v-000-4"  # 빛을 찾는 요청이면 빛 변화가 먼저


def test_overlap_weight_is_added_only_inside_the_pair(tmp_path):
    ts = [_t(tmp_path, 1, box=IN_PAIR), _t(tmp_path, 2, box=IN_BIN), _t(tmp_path, 3, box=PATH)]
    f = _finder(tmp_path, ts, zf=ZO)
    a = plan_answer(zone_main={"weight": 10}, zone_overlap={"weight": 6},
                    zones={"CAM": {"main": ["수거장"], "path": [], "overlap": [PAIR], "confident": True}})
    p = read_plan(a, {"CAM": ZO})
    by = {tid: v for (tid, _), v in scores(f, p, p["zones"]).items()}
    assert by == {"v-000-1": 7 + 10 + 6, "v-000-2": 7 + 10, "v-000-3": 7}


def test_near_is_per_photo(tmp_path):
    ts = [_t(tmp_path, 1), _t(tmp_path, 2, box=FAR)]
    (tmp_path / "v.json").write_text(json.dumps({"samples": [[0.0, [["cup", 0.9, 1850, 990, 1910, 1075, False]]]]}))
    f = _finder(tmp_path, ts, zones=False)
    p = read_plan(plan_answer(near={"want": ["cup"], "weight": 4}), {})
    by = {tid: v for (tid, _), v in scores(f, p, {}).items()}
    assert by == {"v-000-1": 11, "v-000-2": 7}


def test_ties_alternate_videos_then_time(tmp_path):
    ts = []
    for vid, n, start in [("a", 1, 0.0), ("a", 2, 100.0), ("b", 1, 50.0), ("b", 2, 10.0)]:
        t = _t(tmp_path, n)
        t.id, t.start_ms = f"{vid}-000-{n}", start
        t.grids = [str(tmp_path / f"{t.id}.jpg")]
        ts.append(t)
    f = _finder(tmp_path, ts, zones=False)
    (score, photos), = tiers(f, {p: 1 for p in f.photos})
    assert score == 1 and [p[0] for p in photos] == ["a-000-1", "b-000-2", "a-000-2", "b-000-1"]
    out = tiers(f, {("a-000-2", 0): 5, ("a-000-1", 0): 1, ("b-000-1", 0): 1, ("b-000-2", 0): 0})
    assert [(s, [p[0] for p in ps]) for s, ps in out] == [(5, ["a-000-2"]), (1, ["a-000-1", "b-000-1"]), (0, ["b-000-2"])]


# ---------- 흐름 ----------


def test_highest_tier_first_and_down_to_the_end_without_sending_twice(tmp_path):
    ts = [_t(tmp_path, 1, "car", group=2), _t(tmp_path, 2), _t(tmp_path, 3, group=2)]
    e = RankEnv(tmp_path, ts, zones=False)
    st = e.go()
    assert st["status"] == "not_found" and e.sent_tracks() == ["v-000-2", "v-000-3", "v-000-1"]
    assert len(set(e.api.sent)) == 3 and e.llm.calls == 1 and not e.asked
    assert st["query"] == {"targets": [], "question": "사람 찾기", "subject": "사람", "attributes": ["서 있다"]}
    assert st["usage"]["plan"] == {"calls": 1, "prompt_tokens": 10, "completion_tokens": 2}
    assert [c["key"] for c in st["chunks"]] == ["t0:0", "t1:0", "t2:0"]


def test_found_stops_and_only_the_human_decides(tmp_path):
    ts = [_t(tmp_path, 1), _t(tmp_path, 2, group=2), _t(tmp_path, 3, "car", group=2)]
    e = RankEnv(tmp_path, ts, scores={1: 80}, answers=[0], zones=False)
    st = e.go()
    assert st["status"] == "found" and len(e.asked) == 1 and e.sent_tracks() == ["v-000-1", "v-000-2"]


def test_maybe_at_the_end_of_each_tier_then_next_tier(tmp_path):
    ts = [_t(tmp_path, 1), _t(tmp_path, 2, "car", group=2)]
    e = RankEnv(tmp_path, ts, scores={0: 45}, answers=[1], zones=False)
    st = e.go()
    assert "0.4점 이상이던 장면이 1개" in e.asked[0][0] and e.asked[0][1][1] == "없다(다음으로)"
    assert st["status"] == "not_found" and e.sent_tracks() == ["v-000-1", "v-000-2"]
    assert st["scenes"][0]["key"] == "t0:dense"


def test_unsure_zone_is_asked_once_and_used(tmp_path):
    ts = [_t(tmp_path, 1, box=FAR), _t(tmp_path, 2, box=PATH)]
    a = plan_answer(zone_main={"weight": 10}, zones={"CAM": {"main": ["입구"], "path": [], "confident": False}})
    e = RankEnv(tmp_path, ts, answer=a, answers=[1])  # 사람이 "길"을 고른다
    st = e.go()
    assert "어느 구역" in e.asked[0][0] and st["zones_chosen"]["CAM"]["by"] == "human"
    assert st["zones_chosen"]["CAM"]["zones"] == ["길"] and e.sent_tracks()[0] == "v-000-2"
    assert e.llm.calls == 1


def test_human_can_pick_a_pair(tmp_path):
    ts = [_t(tmp_path, 1, box=IN_BIN), _t(tmp_path, 2, box=IN_PAIR)]
    a = plan_answer(zone_main={"weight": 10}, zone_overlap={"weight": 6},
                    zones={"CAM": {"main": ["수거장"], "path": [], "overlap": [], "confident": False}})
    e = RankEnv(tmp_path, ts, answer=a, answers=[2], zf=ZO)  # 0 통로, 1 수거장, 2 겹친 쌍
    st = e.go()
    assert "겹친 부분" in e.asked[0][0] and e.asked[0][1] == ["통로", "수거장", PAIR]
    z = st["zones_chosen"]["CAM"]
    assert z["by"] == "human" and z["overlap"] == [PAIR] and z["zones"] == [] and not z["all"]
    assert e.sent_tracks()[0] == "v-000-2"


def test_sure_zone_is_not_asked(tmp_path):
    ts = [_t(tmp_path, 1, box=FAR), _t(tmp_path, 2, box=NEAR)]
    e = RankEnv(tmp_path, ts, answer=plan_answer(zone_main={"weight": 10}))
    st = e.go()
    assert not e.asked and st["zones_chosen"]["CAM"]["by"] == "model" and e.sent_tracks()[0] == "v-000-2"


def test_budget_question_can_skip_a_tier_or_stop(tmp_path):
    ts = [_t(tmp_path, i) for i in range(3)] + [_t(tmp_path, 9, "car", group=2)]
    e = RankEnv(tmp_path, ts, answers=[1, 0], zones=False, auto_limit=2)
    st = e.go()
    assert "이 묶음은 건너뛰기" in e.asked[0][1] and e.sent_tracks() == ["v-000-9"] and st["status"] == "not_found"
    e = RankEnv(tmp_path / "b", ts, answers=[2], zones=False, auto_limit=2)
    assert e.go()["status"] == "stopped" and not e.api.sent


def test_hard_limit(tmp_path):
    ts = [_t(tmp_path, i) for i in range(3)] + [_t(tmp_path, 9, "car", group=2)]
    e = RankEnv(tmp_path, ts, zones=False, chunk=2, limit=3)
    st = e.go()
    assert st["status"] == "limit" and len(st["answers"]) == 3


class Off(Exception):
    pass


def test_resume_while_waiting_for_human_does_not_ask_terra_again(tmp_path):
    ts = [_t(tmp_path, 1), _t(tmp_path, 2, "car", group=2)]
    e = RankEnv(tmp_path, ts, scores={0: 80}, answers=[0], zones=False)
    ok, e.ask = e.ask, lambda *a, **k: (_ for _ in ()).throw(Off())
    with pytest.raises(Off):
        e.go()
    e.restart()
    e.ask = ok
    e.llm.answer = None  # 다시 부르면 실패하게
    st = e.go()
    assert st["status"] == "found" and len(e.api.sent) == 1 and e.llm.calls == 1


def test_finished_search_is_not_run_again(tmp_path):
    e = RankEnv(tmp_path, [_t(tmp_path, 1)], zones=False)
    assert e.go()["status"] == "not_found"
    e.restart()
    assert e.go()["status"] == "not_found" and len(e.api.sent) == 1 and e.llm.calls == 1


def test_questions_carry_kind_and_photos_for_the_web(tmp_path):
    a_dir, b_dir, c_dir = (tmp_path / x for x in "abc")
    for d in (a_dir, b_dir, c_dir):
        d.mkdir()
    ts = [_t(a_dir, 1), _t(a_dir, 2, group=2), _t(a_dir, 3, "car", group=2)]
    e = RankEnv(a_dir, ts, scores={1: 80}, answers=[0], zones=False)
    st = e.go()
    hits = [int(i) for i, a in st["answers"].items() if a["p"] >= 0.5]
    assert e.data == [{"kind": "hits", "photos": hits}]
    ts = [_t(b_dir, 1), _t(b_dir, 2, "car", group=2)]
    e = RankEnv(b_dir, ts, scores={0: 45}, answers=[1], zones=False)
    st = e.go()
    sc = st["scenes"][0]
    assert e.data == [{"kind": "maybe", "scenes": [[*sc["photos"], *sc["dense"]]]}]
    ts = [_t(c_dir, 1, box=FAR), _t(c_dir, 2, box=PATH)]
    a = plan_answer(zone_main={"weight": 10}, zones={"CAM": {"main": ["입구"], "path": [], "confident": False}})
    e = RankEnv(c_dir, ts, answer=a, answers=[1])
    e.go()
    assert e.data[0] == {"kind": "zone", "camera": "CAM"}
