import numpy as np

from cctv.clip_index import (
    MOTION,
    TRACK,
    WHOLE,
    ClipParams,
    CropPlan,
    build_index,
    index_ok,
    load_index,
    save_index,
)
from cctv.track import Track


def track(tid: str, moved: bool, boxes) -> Track:
    return Track(
        id=tid,
        cls="person",
        conf=0.9,
        start_ms=boxes[0][0],
        end_ms=boxes[-1][0],
        moved=moved,
        direction="",
        n_frames=len(boxes),
        foot_path=[],
        boxes=boxes,
    )


def motion(boxes, size=(640, 360)) -> dict:
    return {
        "params": {"size": list(size)},
        "boxes": boxes,
        "light_boxes": [[0.0, [[0, 0, 640, 360]]]],
    }


def plan(tracks=(), mboxes=(), p=None) -> CropPlan:
    return CropPlan.build("v", list(tracks), motion(list(mboxes)), p or ClipParams())


def kinds(rows):
    return [(r[1], r[2]) for r in rows]


def test_moved_track_every_sample_static_track_every_10s():
    moved = track(
        "v-000-1", True, [(ms, 10, 10, 50, 90) for ms in range(0, 30001, 200)]
    )
    still = track(
        "v-000-2", False, [(ms, 100, 100, 200, 200) for ms in range(0, 30001, 200)]
    )
    pl = plan([moved, still])
    got = {ms: kinds(pl.boxes_at(ms, (1920, 1080))) for ms in np.arange(0, 30001, 500)}
    assert all(("track", "v-000-1") in v for v in got.values())
    assert [ms for ms, v in got.items() if ("track", "v-000-2") in v] == [
        0,
        10000,
        20000,
        30000,
    ]


def test_box_must_be_near_sample_time():
    t = track("v-000-1", True, [(1000.0, 10, 10, 50, 90), (1200.0, 10, 10, 50, 90)])
    pl = plan([t])
    assert pl.boxes_at(500.0, (1920, 1080)) == []  # 가장 가까운 박스가 500ms 떨어짐
    assert kinds(pl.boxes_at(1100.0, (1920, 1080))) == [(TRACK, "v-000-1")]
    assert pl.boxes_at(1500.0, (1920, 1080)) == []


def test_candidate_crops_are_left_to_motion():
    """추적하지 않고 후보에서 잘라 쓴 것(id가 <영상>-m...)은 트랙 사진으로 넣지 않는다."""
    pseudo = track("v-m00001-0", False, [(1000.0, 10, 10, 50, 90)])
    assert plan([pseudo]).boxes_at(1000.0, (1920, 1080)) == []


def test_motion_boxes_scaled_to_frame_and_light_left_out():
    pl = plan(mboxes=[[1000.0, [[320, 180, 64, 36]]]])
    rows = pl.boxes_at(1000.0, (1920, 1080))
    assert rows == [
        [1000.0, MOTION, "", 960, 540, 1152, 648]
    ]  # 640x360 → 1920x1080 (3배)
    assert pl.boxes_at(0.0, (1920, 1080)) == []  # light_boxes(0ms)는 쓰지 않는다


def frames(n=4, step=500.0):
    rng = np.random.default_rng(0)
    for i in range(n):
        yield i * step, rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)


def fake_encode(imgs):
    """사진 크기로 벡터를 만든다(화면 전체와 잘라 낸 사진이 구분된다)."""
    v = np.array([[im.shape[0], im.shape[1], 1.0] for im in imgs], np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_build_save_load_roundtrip(tmp_path):
    t = track("v-000-1", True, [(ms, 100, 100, 200, 300) for ms in range(0, 2001, 200)])
    p = ClipParams(batch=3)
    rows, emb = build_index(
        frames(), plan([t], [[500.0, [[10, 10, 20, 20]]]], p), fake_encode, p
    )
    assert len(rows) == len(emb) == 4 + 4 + 1  # 화면 전체 4, 트랙 4, 차분 1
    assert emb.dtype == np.float16
    assert [r[1] for r in rows[:4]] == [WHOLE, TRACK, WHOLE, TRACK]
    assert rows[0][3:] == [0, 0, 640, 360]

    out = tmp_path / "clip" / "v"
    save_index(out, rows, emb, p, "/v.avi")
    assert index_ok(out, p)
    assert not index_ok(out, ClipParams(model="other"))
    idx = load_index(out)
    assert idx.rows == rows and idx.emb.shape == emb.shape


def test_top_by_kind_skips_near_duplicates():
    from cctv.clip_index import ClipIndex

    rows = [
        [0.0, WHOLE, "", 0, 0, 1, 1],
        [500.0, WHOLE, "", 0, 0, 1, 1],
        [20000.0, WHOLE, "", 0, 0, 1, 1],
        [500.0, TRACK, "t", 0, 0, 1, 1],
    ]
    emb = np.array([[1, 0], [0.9, 0.1], [0.5, 0.5], [1, 0]], np.float32)
    idx = ClipIndex(rows, emb, {})
    got = idx.top(np.array([1, 0], np.float32), WHOLE, k=5, nms_ms=10000)
    assert [r[0] for _, r in got] == [0.0, 20000.0]  # 500ms는 0ms와 같은 장면
    assert [r[1] for _, r in idx.top(np.array([1, 0], np.float32), TRACK)] == [TRACK]
