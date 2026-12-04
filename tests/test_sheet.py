import json
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_live import LiveEnv

from cctv import action, sheet
from cctv.agent import AgentSearch
from cctv.batch import writer
from cctv.live import LiveRun
from cctv.sheet import MAX_H, MAX_W, cell_of, layout, pack, plan_span, plan_track
from cctv.tools import Finder
from cctv.track import Track

VIDEO = "2018-03-07.11-10-01.x"
SMALL = (10, 10, 30, 50)  # 사람 높이 40픽셀 → 조각 약 39×61
BIG = (0, 0, 400, 700)  # 줄여야 하는 큰 조각


def _t(n=1, secs=10.0, box=SMALL, windows=None, group=1):
    boxes = [(i * 200.0, *box) for i in range(int(secs * 5) + 1)]
    wins = windows if windows is not None else [(s * 1000.0, s * 1000.0 + 6000) for s in range(0, max(1, int(secs) - 3), 3)]
    return Track(f"{VIDEO}-000-{n}", "person", 0.9, 0.0, secs * 1000, True, "", 10, boxes=boxes, group=group,
                 grids=[f"old-{k}.jpg" for k in range(len(wins))], windows=wins)


def test_small_people_fill_one_photo_past_24():
    ss = plan_track(_t(secs=30))
    assert len(ss) == 1 and len(ss[0].boxes) > 24
    w, h = ss[0].size
    assert w <= MAX_W and h <= MAX_H and (w < MAX_W or h < MAX_H)  # 빈자리를 잘랐다


def test_overflow_goes_to_next_photo_with_one_shared_moment():
    boxes = [(i * 200.0, *SMALL) for i in range(400)]
    groups = pack(boxes, 1.5)
    cap = (MAX_W // groups[0][1][0]) * (MAX_H // groups[0][1][1])
    assert len(groups) > 1 and all(len(g) <= cap for g, _ in groups)
    assert all(a[-1] == b[0] for (a, _), (b, _) in pairwise(groups))  # 한 순간씩 겹친다
    assert sorted({i for g, _ in groups for i in g}) == list(range(400))


def test_big_crops_are_shrunk_to_the_old_cell():
    w, h = cell_of((0.0, *BIG), 1.5)
    assert w <= 320 and h == 400  # 세로가 꽉 차게 줄였다(글자 띠 포함)
    assert cell_of((0.0, 0, 0, 900, 900), 1.5) == (320, 334)  # 가로가 꽉 찬다
    ss = plan_track(_t(secs=30, box=BIG))
    assert all(s.cell[0] <= 320 and s.cell[1] <= 400 for s in ss)
    assert len(ss[0].boxes) == (MAX_W // w) * (MAX_H // h) >= 6


def test_layout_is_close_to_square():
    c, r = layout(22, (60, 75))
    assert r * 75 <= MAX_H and 0.6 < (c * 60) / (r * 75) < 1.7
    with pytest.raises(ValueError):
        layout(100, (320, 400))


def test_plan_is_the_same_every_time_and_takes_the_old_moments():
    t = _t(secs=20)
    a, b = plan_track(t), plan_track(t)
    assert a == b and len({s.path for s in a}) == len(a)
    times = [x[0] for s in a for x in s.boxes]
    assert times == sorted(times) and len(set(times)) <= 6 * len(t.windows)


def test_serial_track_without_windows_takes_six():
    t = _t(windows=[])
    t.grids, t.grid = [], "old.jpg"
    assert len(plan_track(t)[0].boxes) == 6


def test_dense_takes_every_moment_and_skips_too_short():
    t = _t(secs=20)
    ss = plan_span(t, 2000.0, 8000.0)
    times = [x[0] for x in ss[0].boxes]
    assert len(ss) == 1 and times[0] == 2000.0 and times[-1] == 8000.0 and len(times) == 31
    assert plan_span(t, 2000.0, 2100.0) == []


@pytest.fixture
def video(tmp_path, monkeypatch):
    src = tmp_path / f"{VIDEO}.r13.avi"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 5, (160, 120))
    for i in range(60):
        vw.write(np.full((120, 160, 3), i * 4, np.uint8))
    vw.release()
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / f"{VIDEO}.json").write_text(json.dumps({"source": str(src)}))
    monkeypatch.setattr(action, "MOTION_DIR", tmp_path / "m")
    monkeypatch.setattr(sheet, "OUT_DIR", tmp_path / "s")
    return tmp_path


def test_make_writes_the_planned_size_once(video):
    ss = plan_track(_t(secs=10))
    sheet.make(VIDEO, ss)
    img = cv2.imread(ss[0].path)
    assert img.shape[1::-1] == ss[0].size
    before = Path(ss[0].path).stat().st_mtime_ns
    sheet.make(VIDEO, ss)
    assert Path(ss[0].path).stat().st_mtime_ns == before


def test_finder_prepare_makes_only_new_photos(video):
    f = Finder([_t(secs=10)], {}, {}, video, sheets=True)
    p = f.grid(next(iter(f.photos)))
    assert not Path(p).exists()
    f.prepare([p, "missing-old.jpg"])
    assert cv2.imread(p) is not None
    dense = f.dense(f"{VIDEO}-000-1", 0.0, 3000.0)
    f.prepare(dense)
    assert all(Path(d).exists() for d in dense)


@pytest.fixture
def fake_make(monkeypatch, tmp_path):
    made = []

    def make(video, sheets):
        for s in sheets:
            Path(s.path).parent.mkdir(parents=True, exist_ok=True)
            Path(s.path).write_bytes(b"sheet")
            made.append(s.path)

    monkeypatch.setattr(sheet, "OUT_DIR", tmp_path / "s")
    monkeypatch.setattr(sheet, "make", make)
    return made


class SheetEnv(LiveEnv):
    def __init__(self, tmp, n, scores=None, answers=(), **kw):
        super().__init__(tmp, n, scores, answers, **kw)
        for i, t in enumerate(self.tracks):
            t.id = f"{VIDEO}-000-{i}"
            t.boxes = [(k * 200.0, *SMALL) for k in range(6)]

    def build(self):
        f = Finder(self.tracks, {}, {}, self.tmp, sheets=True)
        run = LiveRun(self.api, self.state, self.st_path, None, log=lambda *a: None, prepare=f.prepare, **self.kw)
        return AgentSearch(self.chat, self.zone, f, run, writer(self.tracks, self.tmp / "r.json"), self.tmp)


def test_agent_sends_new_photos_made_just_before(tmp_path, fake_make):
    e = SheetEnv(tmp_path, 3, {1: 80}, [0])
    st = e.go()
    assert st["status"] == "found" and st["photos"] == "sheet"
    assert all("/s/" in it[1] and it[1] in fake_make for it in st["items"])


def test_agent_dense_uses_new_photos(tmp_path, fake_make):
    e = SheetEnv(tmp_path, 1, {0: 45, 1: 90}, [0])
    st = e.go()
    assert st["status"] == "found" and len(st["scenes"]) == 1
    d = st["items"][st["scenes"][0]["dense"][0]][1]
    assert "-d0-1000-00" in d and d in fake_make
