import numpy as np

from cctv.sweep import SweepParams, iou_matrix, mark_static

P = SweepParams()


def _samples(seconds, dets_at):
    """0.5초 간격 표본. dets_at(t초) → [[cls, conf, x1, y1, x2, y2, False], ...]"""
    return [(t * 1000, dets_at(t)) for t in np.arange(0, seconds, 0.5)]


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    assert np.allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]])
    assert iou_matrix(a, b[:0]).shape == (1, 0)


def test_parked_car_is_static_and_walker_is_not():
    def dets(t):
        car = ["car", 0.9, 100, 100, 300, 200, False]
        x = int(t * 20)  # 사람은 초당 20픽셀씩 움직인다
        person = ["person", 0.8, x, 300, x + 40, 400, False]
        return [car, person]

    s = _samples(120, dets)
    mark_static(s, P)
    mid = s[len(s) // 2][1]
    assert mid[0][6] is True  # 주차된 차
    assert mid[1][6] is False  # 걷는 사람


def test_same_box_different_class_is_not_static():
    s = _samples(120, lambda t: [["person" if int(t) % 2 else "dog", 0.5, 0, 0, 50, 50, False]])
    mark_static(s, P)
    assert not any(d[6] for _, ds in s for d in ds)


def test_too_few_neighbors_is_not_static():
    s = _samples(4, lambda t: [["car", 0.9, 0, 0, 50, 50, False]])
    mark_static(s, P)
    assert not any(d[6] for _, ds in s for d in ds)
