import numpy as np
from test_agent import FAR, NEAR, PATH, _t
from test_rank import RankEnv, _finder, plan_answer

from cctv.agent import run_rank
from cctv.clip_index import MOTION, TRACK, WHOLE, ClipIndex, ClipParams, save_index
from cctv.clip_rank import (
    ClipRanker,
    blocks,
    interleave,
    lines,
    percentile,
    photo_scores,
)
from cctv.rank import read_plan

# ---------- 번갈아 보기 ----------


def test_interleave_takes_turns_and_skips_seen():
    by = {"T": [1, 2, 3, 4, 5], "W": [2, 6, 7], "R": [1, 8]}
    assert interleave(by, ["T", "W", "R"], take=2) == [1, 2, 6, 7, 8, 3, 4, 5]


def test_interleave_moves_on_when_a_line_is_used_up():
    by = {"T": [1], "W": [1, 2, 3, 4]}
    assert interleave(by, ["T", "W"], take=1) == [1, 2, 3, 4]


def test_blocks_cut_by_size():
    assert blocks(list(range(65)), 30) == [
        ("1~30번째", list(range(30))),
        ("31~60번째", list(range(30, 60))),
        ("61~65번째", list(range(60, 65))),
    ]


def test_percentile_is_rank_between_0_and_1():
    assert percentile(np.array([0.3, 0.1, 0.2])).tolist() == [1.0, 0.0, 0.5]


# ---------- terra 답의 순서 ----------


def test_read_plan_puts_track_first_and_fills_missing_lines():
    p = read_plan(plan_answer(order=["M", "X", "M", "T"], phrase=" a person "), {})
    assert p["order"] == ["T", "M", "W", "R"] and p["phrase"] == "a person"
    assert read_plan({}, {})["order"] == ["T", "W", "M", "R"]


# ---------- 사진마다 CLIP 점수 ----------


def _index(rows, emb):
    return ClipIndex(rows, np.asarray(emb, np.float32), {})


def test_photo_scores_by_kind(tmp_path):
    ts = [_t(tmp_path, 1, box=NEAR), _t(tmp_path, 2, box=FAR)]
    f = _finder(tmp_path, ts, zones=False)
    rows = [
        [0.0, WHOLE, "", 0, 0, 1920, 1080],
        [0.0, TRACK, "v-000-1", *NEAR],
        [0.0, TRACK, "v-000-2", *FAR],
        [0.0, MOTION, "", *FAR],  # 트랙 2 박스와 겹친다
        [0.0, MOTION, "", *PATH],  # 어느 트랙과도 겹치지 않는다
        [5000.0, WHOLE, "", 0, 0, 1920, 1080],  # 시간창(0~1초) 밖
    ]
    emb = [[0.5, 0.5], [0.2, 0.8], [0.9, 0.1], [0.7, 0.3], [0.1, 0.9], [1.0, 0.0]]
    got = photo_scores(f, {"v": _index(rows, emb)}, np.array([1.0, 0.0], np.float32))
    one, two = got[("v-000-1", 0)], got[("v-000-2", 0)]
    assert one[0] == two[0] == 0.0  # 화면 전체 두 장 중 시간창 안 것은 낮은 쪽
    assert (one[1], two[1]) == (0.0, 1.0)  # 트랙 사진은 자기 트랙 것만
    assert (one[2], two[2]) == (0.0, 1.0)  # 차분 사진은 박스가 겹치는 트랙에만


def test_lines_break_ties_by_track_score(tmp_path):
    ts = [_t(tmp_path, 1), _t(tmp_path, 2), _t(tmp_path, 3)]
    f = _finder(tmp_path, ts, zones=False)
    clip = {
        ("v-000-1", 0): (0.5, 0.1, 0.0),
        ("v-000-2", 0): (0.5, 0.9, 0.0),
        ("v-000-3", 0): (0.9, 0.5, 1.0),
    }
    rank = {("v-000-1", 0): 7, ("v-000-2", 0): 1, ("v-000-3", 0): 1}
    ls = lines(f, clip, rank)
    ids = {k: [p[0][-1] for p in v] for k, v in ls.items()}
    assert ids == {
        "T": ["2", "3", "1"],
        "W": ["3", "2", "1"],
        "M": ["3", "2", "1"],
        "R": ["1", "2", "3"],
    }


class FakeEncoder:
    def texts(self, texts):
        return np.array([[1.0, 0.0]], np.float32)


def test_clip_ranker_reads_saved_index(tmp_path):
    ts = [_t(tmp_path, 1, box=NEAR), _t(tmp_path, 2, box=FAR)]
    f = _finder(tmp_path, ts, zones=False)
    rows = [
        [0.0, WHOLE, "", 0, 0, 1920, 1080],
        [0.0, TRACK, "v-000-1", *NEAR],
        [0.0, TRACK, "v-000-2", *FAR],
    ]
    save_index(
        tmp_path / "clip" / "v",
        rows,
        np.array([[1, 0], [0, 1], [1, 0]], np.float16),
        ClipParams(),
        "",
    )
    ranker = ClipRanker(tmp_path / "clip", FakeEncoder())
    plan = {"order": ["T", "W", "M", "R"], "phrase": "x"}
    rank = {p: 0 for p in f.photos}
    ((label, photos),) = ranker.blocks(f, plan, rank)
    assert label == "1~2번째" and [p[0] for p in photos] == ["v-000-2", "v-000-1"]
    assert ClipRanker(tmp_path / "none", FakeEncoder()).blocks(f, plan, rank) is None


# ---------- 검색 흐름 ----------


class FakeClip:
    def __init__(self, order=None):
        self.order, self.got = order, None

    def blocks(self, finder, plan, rank):
        self.got = plan
        if self.order is None:
            return None
        ps = {p[0]: p for p in finder.photos}
        return blocks([ps[t] for t in self.order], 2)


def test_rank_search_follows_clip_blocks(tmp_path):
    ts = [_t(tmp_path, 1), _t(tmp_path, 2), _t(tmp_path, 3)]
    e = RankEnv(
        tmp_path, ts, answer=plan_answer(order=["R", "W"], phrase=""), zones=False
    )
    clip = FakeClip(["v-000-3", "v-000-1", "v-000-2"])
    search = e.build()
    search.clip = clip
    st = run_rank(search, tmp_path / "s.sqlite", e.ask)
    assert st["status"] == "not_found" and e.sent_tracks() == [
        "v-000-3",
        "v-000-1",
        "v-000-2",
    ]
    assert [c["key"] for c in st["chunks"]] == ["t0:0", "t1:0"]  # 2장씩 묶음 두 개
    assert (
        clip.got["order"] == ["T", "R", "W", "M"] and clip.got["phrase"] == "사람 찾기"
    )  # 문구가 없으면 요청 그대로


def test_rank_search_falls_back_to_score_tiers_without_index(tmp_path):
    ts = [_t(tmp_path, 1, "car", group=2), _t(tmp_path, 2), _t(tmp_path, 3, group=2)]
    e = RankEnv(tmp_path, ts, zones=False)
    search = e.build()
    search.clip = FakeClip(None)
    run_rank(search, tmp_path / "s.sqlite", e.ask)
    assert e.sent_tracks() == ["v-000-2", "v-000-3", "v-000-1"]  # 기존 점수 순
