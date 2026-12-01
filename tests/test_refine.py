from itertools import pairwise

from cctv.candidates import Candidate
from cctv.refine import RefineParams, match_candidates, thin, windows

P = RefineParams()


def test_windows_cover_track():
    assert windows(0, 4000, 6000, 3000) == [(0, 4000)]
    w = windows(0, 13000, 6000, 3000)
    assert w[0] == (0, 6000) and w[-1][1] >= 13000 and all(b - a == 6000 for a, b in w)


def test_thin_keeps_recent_dense_and_old_sparse():
    crops = [(i * 200.0, b"") for i in range(200)]  # 40초, 0.2초 간격
    out = thin(crops, keep_dense=30)
    assert out[-30:] == crops[-30:]
    old = [ms for ms, _ in out[:-30]]
    assert all(b - a >= 1000 for a, b in pairwise(old))


def _cand(cid, group, cls, static, start, boxes):
    return Candidate(cid, group, cls, static, False, start, None if start is None else start + 5000, boxes)


def test_match_candidates_by_class_time_and_place():
    sboxes = [(1000.0, 0, 0, 100, 100), (2000.0, 10, 0, 110, 100)]
    cands = [
        _cand("a", 1, "person", False, 0, [(1500.0, 5, 0, 105, 100)]),  # 맞음
        _cand("b", 1, "dog", False, 0, [(1500.0, 5, 0, 105, 100)]),  # 클래스 다름
        _cand("c", 2, "person", False, 0, [(9000.0, 5, 0, 105, 100)]),  # 시간 다름
        _cand("d", 2, "person", False, 0, [(1500.0, 500, 500, 600, 600)]),  # 자리 다름
        _cand("e", 2, "person", True, None, [(0.0, 0, 0, 100, 100)]),  # 짝 없는 정지: 자리만 본다
    ]
    assert [c.id for c in match_candidates("person", sboxes, cands, P)] == ["a", "e"]
