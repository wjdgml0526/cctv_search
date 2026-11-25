import numpy as np

from cctv.track import crop, direction, is_moving, make_grid, pick_even


def test_direction():
    assert direction((0, 0), (1, 1), 10) == "제자리"
    assert direction((0, 100), (100, 100), 10) == "오른쪽으로"
    assert direction((100, 100), (100, 0), 10) == "위로"
    assert direction((100, 0), (0, 100), 10) == "왼쪽 아래로"


def test_is_moving():
    still = [(100, 100, 150, 200)] * 10  # 박스 높이 100, 제자리
    jitter = [(100 + i % 3, 100, 150 + i % 3, 200) for i in range(10)]
    walk = [(100 + 10 * i, 100, 150 + 10 * i, 200) for i in range(10)]  # 90px 이동
    assert not is_moving(still, 0.5)
    assert not is_moving(jitter, 0.5)
    assert is_moving(walk, 0.5)


def test_crop_stays_inside_frame():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    c = crop(frame, (1900, 1060, 1920, 1080), 1.5)  # 오른쪽 아래 끝의 작은 박스
    assert c.shape[0] > 0 and c.shape[1] > 0
    assert c.shape[0] <= 1080 and c.shape[1] <= 1920


def test_make_grid_shape():
    crops = [np.full((h, 50, 3), 100, np.uint8) for h in (80, 200, 30, 120, 60)]
    g = make_grid(crops, ["a"] * 5, (320, 400), cols=3)
    assert g.shape == (800, 960, 3)  # 5장 → 2줄 3칸


def test_pick_even():
    assert pick_even(list(range(10)), 3) == [0, 4, 9]
    assert pick_even([1, 2], 6) == [1, 2]


def test_save_load_keeps_boxes_and_reads_old_cache(tmp_path):
    import json

    from cctv.track import Track, TrackParams, load_tracks, save_tracks

    t = Track("v-000-1", "person", 0.9, 0.0, 400.0, True, "위로", 10,
              foot_path=[(1, 2)], boxes=[(0.0, 1, 2, 3, 4), (200.0, 5, 6, 7, 8)])
    path = tmp_path / "t.json"
    save_tracks(path, [t], TrackParams())
    assert load_tracks(path)[0].boxes == [(0.0, 1, 2, 3, 4), (200.0, 5, 6, 7, 8)]

    old = json.loads(path.read_text())
    del old["tracks"][0]["boxes"]  # boxes가 생기기 전 캐시
    path.write_text(json.dumps(old))
    assert load_tracks(path)[0].boxes == []
