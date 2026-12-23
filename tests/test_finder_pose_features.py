from cctv.finder import pose_features as pf


def row(box, pts, conf=0.9):
    """pts: {관절 이름: (x, y)}. 없는 관절은 확신도 0."""
    k = []
    for n in pf.NAMES:
        x, y = pts.get(n, (0, 0))
        k += [x, y, 90 if n in pts else 0]
    return [conf, *box, *k]


STAND = {"l_shoulder": (40, 20), "r_shoulder": (60, 20), "l_hip": (42, 60), "r_hip": (58, 60),
         "l_knee": (42, 80), "r_knee": (58, 80), "l_wrist": (20, 50), "r_wrist": (80, 50)}
POCKET = STAND | {"l_wrist": (43, 62)}


def test_person_and_measures():
    p = pf.Person.from_row(500, row((30, 10, 70, 100), STAND))
    assert p.box == (30, 10, 70, 100) and p.height == 90 and pf.kp(p, "nose") is None
    assert pf.torso(p) == 40
    assert round(pf.wrist_to_hip(p), 2) == round(((42 - 20) ** 2 + 10 ** 2) ** 0.5 / 40, 2)
    q = pf.Person.from_row(500, row((30, 10, 70, 100), POCKET))
    assert pf.wrist_to_hip(q) < 0.1
    assert pf.hand_in(p, (70, 40, 90, 60)) and not pf.hand_in(p, (0, 0, 10, 10))
    assert not pf.wrist_below_knee(p)
    assert pf.wrist_below_knee(pf.Person.from_row(0, row((0, 0, 1, 1), STAND | {"r_wrist": (60, 90)})))
    assert pf.wrist_to_hip(pf.Person.from_row(0, row((0, 0, 1, 1), {}))) == float("inf")


def test_link_and_spans():
    data = {"samples": [[0, [row((30, 10, 70, 100), STAND), row((300, 10, 340, 100), STAND)]],
                        [500, [row((302, 10, 342, 100), STAND), row((31, 10, 71, 100), POCKET)]],
                        [1000, [row((32, 10, 72, 100), POCKET)]],
                        [4000, [row((33, 10, 73, 100), POCKET)]]]}
    tracks = pf.link(pf.people(data))
    assert sorted(len(t) for t in tracks) == [1, 2, 3]  # 4초 샘플은 끊겨 새 줄
    found = pf.spans(tracks, lambda p: pf.wrist_to_hip(p) < 0.35)
    assert [(s["start_ms"], s["end_ms"], s["hits"]) for s in found] == [(0.0, 1500.0, 2), (3500.0, 4500.0, 1)]
    assert pf.spans(tracks, lambda p: pf.wrist_to_hip(p) < 0.35, min_hits=2)[0]["box"] == [31, 10, 72, 100]
    sc = pf.to_scenes("v", found[:1])
    assert sc == [{"video": "v", "start_ms": 0.0, "end_ms": 1500.0, "box": [31, 10, 72, 100], "track": None,
                   "note": "자세 2회"}]


def test_falls():
    t = [pf.Person.from_row(0, row((30, 10, 70, 100), {})),
         pf.Person.from_row(500, row((30, 30, 75, 100), {})),
         pf.Person.from_row(1000, row((10, 70, 100, 100), {})),
         pf.Person.from_row(1500, row((10, 72, 100, 100), {}))]
    assert pf.falls(t) == [{"start_ms": 0.0, "end_ms": 1500.0, "box": [10, 10, 100, 100]}]
    assert pf.falls(t[:2]) == []
    assert pf.falls(t, window_ms=400) == []
