import json
from itertools import pairwise

import cv2
import numpy as np
import pytest

from cctv import action
from cctv.action import ActionGrids, Spacing, plan_grids, spacing_of
from cctv.search import parse_prompt
from cctv.track import Track


def _t(tid="2018-03-07.11-10-01.x-000-1", secs=10.0, moved=True, group=1):
    boxes = [(i * 200.0, 10, 10, 60, 90) for i in range(int(secs * 5) + 1)]
    return Track(tid, "person", 0.9, 0.0, secs * 1000, moved, "", 10, boxes=boxes, group=group, grids=["old.jpg"])


@pytest.mark.parametrize("s,gap", [(0.7, 0.35), (3, 1.5), (0.1, 0.2), (60, 2.0)])
def test_spacing(s, gap):
    sp = spacing_of(s)
    assert sp.gap_s == gap and sp.span_s == gap * 5 and sp.step_s == gap * 4


@pytest.mark.parametrize("s", [None, 0, -1, "3", True, float("nan"), float("inf")])
def test_bad_length_falls_back(s):
    assert spacing_of(s) is None


def test_neighbouring_cells_share_a_grid():
    t, sp = _t(), Spacing(0.4)
    plan = plan_grids(t, sp)
    times = [[t.boxes[i][0] for i in idx] for idx in plan.values()]
    assert all(len(x) == 6 for x in times[:-1])
    assert all(np.allclose(np.diff(x), 400, atol=201) for x in times[:-1])
    assert all(b[0] <= a[-1] for a, b in pairwise(times))  # 이웃한 격자는 칸 하나가 겹친다


def test_still_capped_moving_and_motion_not():
    sp = Spacing(0.2)
    assert len(plan_grids(_t(secs=60), sp)) > 30
    assert len(plan_grids(_t(secs=60, moved=False), sp)) == 3
    assert len(plan_grids(_t(secs=60, moved=False, group=3), sp)) > 30
    t = _t()
    t.grids = []
    assert plan_grids(t, sp) == {}  # 원래 격자가 없는 트랙(정지 물체)은 새로 만들지 않는다


def test_prepare_writes_only_missing(tmp_path, monkeypatch):
    src = tmp_path / "2018-03-07.11-10-01.x.r13.avi"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    for i in range(40):
        vw.write(np.full((120, 160, 3), i * 5, np.uint8))
    vw.release()
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "2018-03-07.11-10-01.x.json").write_text(json.dumps({"source": str(src)}))
    monkeypatch.setattr(action, "MOTION_DIR", tmp_path / "m")
    monkeypatch.setattr(action, "OUT_DIR", tmp_path / "g")
    t = _t(secs=3)
    ag = ActionGrids([t], Spacing(0.4))
    first, second = ag.paths(t)[:2]
    ag.prepare([first])
    assert cv2.imread(first) is not None and not (tmp_path / second).exists()
    before = (tmp_path / first).stat().st_mtime_ns
    ag.prepare([first, second])
    assert (tmp_path / first).stat().st_mtime_ns == before and cv2.imread(second) is not None


def test_parse_asks_for_length_only_when_wanted():
    seen = []

    class L:
        def json(self, m, schema, max_tokens):
            seen.append("action_s" in schema["required"])
            return {"targets": ["person"], "question": "q", "subject": "사람", "attributes": [], "action_s": 0.7}

    assert parse_prompt(L(), "p", attrs=True, action=True)["action_s"] == 0.7
    parse_prompt(L(), "p", attrs=True)
    assert seen == [True, False]
