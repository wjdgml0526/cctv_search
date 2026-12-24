import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from cctv.finder import photos
from cctv.finder.photos import Photo, Scene, Shot, box_at, layout, make, plan, times

VIDEO = "2018-03-07.11-10-01.11-15-01.bus.G506"  # MEVA 형식 이름: 시작 시각 11:10:01


def test_scene_id_ignores_source_and_round_trips():
    a = Scene(VIDEO, 1000, 5000, box=(1, 2, 30, 40), source="clip", note="x", extra={"score": 0.3})
    b = Scene(VIDEO, 1000.2, 5000, box=[1, 2, 30, 40], source="pose")
    assert a.id == b.id and len(a.id) == 10
    assert Scene(VIDEO, 1000, 5000).id != a.id
    d = json.loads(json.dumps(a.to_dict()))
    assert Scene.from_dict(d) == a and d["id"] == a.id and Scene.from_dict(d).extra == {"score": 0.3}
    with pytest.raises(ValueError):
        Scene(VIDEO, 5000, 1000)


def test_times_pads_clamps_and_keeps_the_end():
    s = Scene(VIDEO, 1000, 3000)
    assert times(s, 1000) == [1000, 2000, 3000]
    assert times(s, 1000, pad_ms=1500) == [0, 1000, 2000, 3000, 4000, 4500]  # 앞은 0에서 자른다
    assert times(s, 1000, pad_ms=1500, duration_ms=3200) == [0, 1000, 2000, 3200]
    assert times(Scene(VIDEO, 1000, 3600), 1000) == [1000, 2000, 3000, 3600]  # 끝 시각은 늘 들어간다
    assert times(Scene(VIDEO, 1000, 3300), 1000) == [1000, 2000, 3300]  # 끝이 가까우면 마지막을 옮긴다
    many = times(Scene(VIDEO, 0, 10_000), 200, max_shots=5)
    assert len(many) == 5 and many[0] == 0 and many[-1] == 10_000
    with pytest.raises(ValueError):
        times(s, 10)


def test_box_at_uses_the_nearest_box_within_a_second():
    boxes = [(0.0, 0, 0, 10, 10), (2000.0, 5, 5, 20, 20)]
    assert box_at(boxes, 900) == (0, 0, 10, 10)
    assert box_at(boxes, 1100) == (5, 5, 20, 20)
    assert box_at(boxes, 3500) is None
    assert box_at([], 0) is None


def test_plan_crop_follows_track_and_falls_back_to_scene_box():
    s = Scene(VIDEO, 0, 4000, box=(100, 100, 150, 200), track="t1")
    boxes = [(0.0, 10, 10, 60, 110), (1000.0, 20, 10, 70, 110)]
    ps = plan(s, 1000, boxes=boxes)
    shots = [sh for p in ps for sh in p.shots]
    assert [sh.box for sh in shots] == [(10, 10, 60, 110), (20, 10, 70, 110), (20, 10, 70, 110),
                                        (100, 100, 150, 200), (100, 100, 150, 200)]
    assert all(sh.mark is None for sh in shots) and all(p.size[0] <= 960 and p.size[1] <= 800 for p in ps)
    assert ps == plan(s, 1000, boxes=boxes)  # 늘 같은 계획, 같은 이름
    assert plan(s, 500, boxes=boxes)[0].path != ps[0].path
    with pytest.raises(ValueError):
        plan(Scene(VIDEO, 0, 1000), 500)  # 자를 곳이 없다


def test_plan_frame_marks_the_box_and_splits_with_overlap():
    s = Scene(VIDEO, 0, 9000, box=(100, 100, 300, 300))
    ps = plan(s, 1000, mode="frame")  # 10장, 한 장에 4칸(480×284, 2×2)
    assert all(p.cell == (480, 284) and all(sh.mark == s.box for sh in p.shots) for p in ps)
    assert [len(p.shots) for p in ps] == [4, 4, 4]
    assert ps[0].shots[-1] == ps[1].shots[0]  # 경계 순간이 겹친다
    assert sorted({sh.ms for p in ps for sh in p.shots}) == [i * 1000.0 for i in range(10)]
    assert ps[0].tokens == 30 * 18 * 12 // 10  # 960×568 → 32픽셀 30×18조각 × 1.2


def test_frame_mark_follows_the_track():
    s = Scene(VIDEO, 0, 2000, box=(0, 0, 9, 9), track="t1")
    ps = plan(s, 1000, mode="frame", boxes=[(0.0, 10, 10, 60, 110), (2000.0, 300, 10, 350, 110)])
    assert [sh.mark for sh in ps[0].shots] == [(10, 10, 60, 110), (10, 10, 60, 110), (300, 10, 350, 110)]
    assert plan(Scene(VIDEO, 0, 1000), 1000, mode="frame")[0].shots[0].mark is None  # 볼 곳이 없으면 테두리도 없다


def test_one_cell_per_photo_does_not_loop():
    assert photos._pack([(900, 700)] * 3) == [([0], (900, 700)), ([1], (900, 700)), ([2], (900, 700))]


def test_layout_is_near_square():
    assert layout(4, (480, 284)) == (2, 2)
    assert layout(3, (300, 300)) == (2, 2)  # 1×3보다 정사각형에 가깝다
    with pytest.raises(ValueError):
        layout(5, (480, 284))


@pytest.fixture
def video(tmp_path, monkeypatch):
    """5fps, 20초. 프레임 i는 밝기 i(0~99), 2초부터 왼쪽 위에 흰 상자."""
    src = tmp_path / f"{VIDEO}.r13.avi"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 5, (320, 180))
    for i in range(100):
        f = np.full((180, 320, 3), i * 2, np.uint8)
        if i >= 10:
            f[10:60, 10:60] = 255
        vw.write(f)
    vw.release()
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / f"{VIDEO}.json").write_text(json.dumps({"source": str(src)}))
    monkeypatch.setattr(photos, "MOTION_DIR", tmp_path / "m")
    monkeypatch.setattr(photos, "OUT_DIR", tmp_path / "out")
    return tmp_path


def test_probe_and_read_frames(video):
    src = photos.source_of(VIDEO)
    size, dur = photos.probe(src)
    assert size == (320, 180) and dur == pytest.approx(20_000)
    fr = photos.read_frames(src, [0, 4000, 4000, 19_800])
    assert fr[4000][150, 300].mean() == pytest.approx(20 * 2, abs=6)  # 4초 = 프레임 20(상자 밖에서 잰다)
    assert fr[19_800][150, 300].mean() == pytest.approx(99 * 2, abs=6)
    with pytest.raises(RuntimeError, match="영상 끝"):
        photos.read_frames(src, [4000, 99_000])


def test_read_frames_seek_gives_the_same_frames(video, monkeypatch):
    src = photos.source_of(VIDEO)
    ts = [0, 1100, 12_345, 15_000, 19_800]
    jumped = photos.read_frames(src, ts)  # 1100 → 12345는 10초를 넘어 건너뛴다
    monkeypatch.setattr(photos, "SEEK_MIN_MS", 1e9)
    straight = photos.read_frames(src, ts)
    assert all(np.array_equal(jumped[t], straight[t]) for t in ts)
    monkeypatch.setattr(photos, "SEEK_MIN_MS", 0.0)  # 늘 건너뛰어도 같다
    monkeypatch.setattr(photos, "SEEK_BACK_MS", 0.0)
    assert all(np.array_equal(photos.read_frames(src, ts)[t], straight[t]) for t in ts)


def test_make_writes_planned_sizes_once(video):
    s = Scene(VIDEO, 1000, 3000, box=(10, 10, 60, 60))
    ps = plan(s, 1000, mode="frame", frame_size=(320, 180)) + plan(s, 1000)
    made = make(ps)
    assert sorted(made) == sorted(p.path for p in ps)
    for p in ps:
        img = cv2.imread(p.path)
        assert img.shape[1::-1] == p.size
    frame = cv2.imread(ps[0].path)
    # 320×180 화면은 줄이지 않고 칸(320×194)을 꽉 채운다. 상자 (10, 10, 60, 60)에 빨간 테두리
    assert ps[0].cell == (320, 194)
    edge = frame[photos.LABEL_H + 10, 15:55].astype(int)
    assert (edge[:, 2] > 150).all() and (edge[:, 0] < 100).all()
    before = Path(ps[0].path).stat().st_mtime_ns
    assert make(ps) == []
    assert Path(ps[0].path).stat().st_mtime_ns == before


def test_crop_cuts_the_box_at_the_right_time(video):
    p = Photo(str(video / "o.jpg"), VIDEO, "x", (Shot(1000, (10, 10, 60, 60)), Shot(3000, (10, 10, 60, 60))),
              (100, 114), (2, 1))
    make([p])
    img = cv2.imread(p.path).astype(int)
    # 조각(72×72)이 칸 가운데(x 14~)에 놓이고 상자는 조각의 10~60 자리다
    left, right = img[photos.LABEL_H + 40, 30:70], img[photos.LABEL_H + 40, 130:170]
    assert left.max() < 100 < right.min()  # 1초에는 상자가 없고 3초에는 있다


def test_plan_singles_one_shot_per_photo():
    s = Scene(VIDEO, 0, 2000, box=(100, 100, 150, 200), track="t1")
    boxes = [(0.0, 10, 10, 60, 110), (1000.0, 20, 10, 70, 110)]
    ps = photos.plan_singles(s, 1000, boxes=boxes)
    assert [p.shots[0].box for p in ps] == [(10, 10, 60, 110), (20, 10, 70, 110), (20, 10, 70, 110)]
    assert all(p.single and p.layout == (1, 1) and p.cell == (320, 320) for p in ps)
    assert len({p.path for p in ps}) == 3 and ps == photos.plan_singles(s, 1000, boxes=boxes)
    fr = photos.plan_singles(s, 1000, mode="frame", boxes=boxes)
    assert all(p.cell == (640, 360) and p.shots[0].box is None and p.shots[0].mark for p in fr)
    assert {p.path for p in fr}.isdisjoint(p.path for p in ps)
    assert len(photos.plan_singles(Scene(VIDEO, 0, 10_000, box=(0, 0, 5, 5)), 200, max_shots=12)) == 12
    with pytest.raises(ValueError):
        photos.plan_singles(Scene(VIDEO, 0, 1000), 500)  # 자를 곳이 없다


def test_make_singles(video):
    s = Scene(VIDEO, 3000, 4000, box=(10, 10, 60, 60))
    crop_ps = photos.plan_singles(s, 1000)
    frame_ps = photos.plan_singles(s, 1000, mode="frame")
    make(crop_ps + frame_ps)
    c = cv2.imread(crop_ps[0].path)
    assert c.shape[:2] == (320, 320)
    assert c[160, 160].min() > 200  # 상자(흰색)가 가운데에 크게
    f = cv2.imread(frame_ps[0].path).astype(int)
    assert f.shape[:2] == (360, 640)
    # 320×180 화면을 2배로 키워 꽉 채운다. 상자 위쪽 변 (y=20, x 30~110)에 빨간 테두리
    edge = f[20, 40:100]
    assert (edge[:, 2] > 150).all() and (edge[:, 0] < 100).all()
