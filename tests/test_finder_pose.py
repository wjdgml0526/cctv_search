from pathlib import Path

import pytest

from cctv.finder import pose
from cctv.finder.coverage import upper_95


def test_intervals():
    assert pose.union([(5, 8), (0, 2), (1, 3), (8, 9), (4, 4)]) == [(0, 3), (5, 9)]
    assert pose.subtract([(0, 10)], [(2, 3), (5, 20)]) == [(0, 2), (3, 5)]
    assert pose.subtract([(0, 10)], []) == [(0, 10)] and pose.subtract([(0, 10)], [(0, 10)]) == []
    assert pose.total([(0, 2), (1, 4)]) == 4


def test_merge_scanned_and_save(tmp_path):
    p = pose.pose_path("v", tmp_path)
    d = pose.load(p)
    d = pose.merge(d, [[0, []], [500, [[0.9, 1, 2, 3, 4]]]], 0, 500, 500)
    d = pose.merge(d, [[500, [[0.8, 1, 2, 3, 4]]], [1000, []]], 500, 1000, 250)
    pose.save(p, d)
    d = pose.load(p)
    assert [ms for ms, _ in d["samples"]] == [0, 500, 1000] and d["samples"][1][1][0][0] == 0.8
    assert pose.scanned(d, 500) == [(0, 1000)] and pose.scanned(d, 250) == [(500, 1000)]


def test_estimate_and_upper_bound():
    assert pose.estimate_s([], 500) == 0
    assert 200 < pose.estimate_s([(0, 3_600_000)], 500) < 400  # 1시간 0.5초 간격: 약 4~5분
    assert upper_95(20) == 0.139 and upper_95(30) == 0.095 and upper_95(0) is None


@pytest.mark.skipif(not (Path("/dev/nvidia0").exists() and pose.MODEL.exists()), reason="GPU나 자세 가중치 없음")
def test_run_scan_on_a_small_video(tmp_path):
    import cv2
    import numpy as np

    src = tmp_path / "v.avi"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 5, (320, 180))
    for i in range(50):
        vw.write(np.full((180, 320, 3), i * 4, np.uint8))
    vw.release()
    samples, secs = pose.run_scan(src, [(0, 2000), (6000, 7000)], 500, 300)
    assert [ms for ms, _ in samples] == [0, 500, 1000, 1500, 2000, 6000, 6500, 7000]
    assert all(dets == [] for _, dets in samples) and secs > 0  # 빈 화면에는 사람이 없다
    with pytest.raises(RuntimeError):
        pose.run_scan(tmp_path / "nope.avi", [(0, 1000)], 500, 60)
