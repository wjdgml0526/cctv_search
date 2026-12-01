from cctv.candidates import Event, build_candidates, is_match, link_events

MOTION_PARAMS = {"size": [640, 360]}


def motion(boxes=(), light=()):
    """원본 1920×1080, 줄인 크기 640×360(3배). 박스는 줄인 크기 x, y, w, h."""
    return {"params": MOTION_PARAMS, "frame_size": [1920, 1080], "boxes": list(boxes), "light_boxes": list(light)}


def walker(t0, t1, y=300, cls="person", static=False):
    """t0~t1초 동안 0.5초마다 오른쪽으로 30픽셀씩 가는 검출(원본 크기)."""
    out = []
    t = t0
    while t <= t1:
        x = 100 + (t - t0) * 60
        out.append((t * 1000, [[cls, 0.9, x, y, x + 60, y + 150, static]]))
        t += 0.5
    return out


def test_link_events_splits_by_gap_and_place():
    pts = [(0, "person", (0, 0, 10, 10), False), (500, "person", (5, 0, 15, 10), False),
           (5000, "person", (5, 0, 15, 10), False),  # 시간 간격이 커서 새 사건
           (500, "person", (500, 500, 510, 510), False)]  # 멀리 떨어져 새 사건
    evs = link_events(pts, 2000, 2.0)
    assert sorted(len(e.points) for e in evs) == [1, 1, 2]


def test_groups_both_yolo_only_motion_only():
    samples = walker(10, 14) + walker(40, 44, y=700)  # 두 번째 사람은 차분에 안 잡힘
    # 첫 사람과 같은 자리·시간의 차분 덩어리(줄인 크기), 그리고 사람 없는 곳의 덩어리
    mot = [[10_000 + i * 200, [[(100 + i * 12) // 3, 100, 20, 50]]] for i in range(20)]
    mot += [[70_000 + i * 200, [[500, 50, 10, 10]]] for i in range(5)]
    cands = build_candidates("v", motion(mot), samples)
    groups = sorted((c.group, round(c.start_ms / 1000)) for c in cands)
    assert groups == [(1, 10), (2, 40), (3, 70)]
    assert all(c.id.startswith("v-c") for c in cands)


def test_static_car_matched_only_at_motion_moment():
    samples = [(t * 500.0, [["car", 0.9, 1000, 600, 1300, 800, True]]) for t in range(240)]
    light = [[60_000 + i * 200, [[1100 // 3, 650 // 3, 20, 20]]] for i in range(4)]  # 차에 비친 빛
    cands = build_candidates("v", motion(light=light), samples)
    c, m = sorted(cands, key=lambda c: c.group)
    assert (c.group, c.cls, c.static, c.light) == (1, "car", True, True)
    assert 59_000 <= c.start_ms <= c.end_ms <= 61_000
    # 박스는 대표 박스 하나를 차분 시각마다 둔다(1시간치 박스를 들고 있지 않는다)
    assert len(c.boxes) == 4 and {b[1:] for b in c.boxes} == {(1000, 600, 1300, 800)}
    # 정지 물체하고만 짝이 된 차분은 ③으로도 남는다(앞을 지나간 고양이일 수 있다)
    assert (m.group, m.light) == (3, True)


def test_single_unmatched_detection_is_pushed_back():
    samples = [(10_000.0, [["parking meter", 0.26, 0, 0, 50, 80, False]])] + walker(30, 34)
    cands = sorted(build_candidates("v", motion(), samples), key=lambda c: c.start_ms)
    assert [(c.group, c.static) for c in cands] == [(2, True), (2, False)]


def test_static_car_without_motion_has_no_window():
    samples = [(t * 500.0, [["car", 0.9, 1000, 600, 1300, 800, True]]) for t in range(240)]
    (c,) = build_candidates("v", motion(), samples)
    assert (c.group, c.static, c.start_ms) == (2, True, None)


def test_is_match_needs_time_and_place():
    y = Event("person", [(1000, (0, 0, 100, 100))])
    assert is_match(y, Event("motion", [(1800, (90, 0, 150, 100))]), 1000, 1.2)
    assert not is_match(y, Event("motion", [(2500, (90, 0, 150, 100))]), 1000, 1.2)
    assert not is_match(y, Event("motion", [(1000, (500, 500, 600, 600))]), 1000, 1.2)
