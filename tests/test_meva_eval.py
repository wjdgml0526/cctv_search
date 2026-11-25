from cctv.track import Track
from scripts.meva_eval import Actor, iou, track_hits_actor


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 50 / 150) < 1e-9


def _track(cls, boxes):
    return Track("v-000-1", cls, 0.9, 0.0, 1000.0, True, "위로", 10, boxes=boxes)


def test_track_hits_actor_needs_three_overlaps_in_span():
    gt = {f: (100, 100, 200, 300) for f in range(0, 31)}  # 0~1초
    actor = Actor(id1=1, kind="person", start_f=0, end_f=30)
    same = [(ms, 100, 100, 200, 300) for ms in (0.0, 200.0, 400.0)]
    assert track_hits_actor(_track("person", same), actor, gt)
    two_of_five = same[:2] + [(ms, 500, 500, 600, 700) for ms in (400.0, 600.0, 800.0)]
    assert not track_hits_actor(_track("person", two_of_five), actor, gt)  # 5개 중 2번뿐
    far = [(ms, 500, 500, 600, 700) for ms in (0.0, 200.0, 400.0)]
    assert not track_hits_actor(_track("person", far), actor, gt)
    late = [(ms, 100, 100, 200, 300) for ms in (2000.0, 2200.0, 2400.0)]  # 구간 밖
    assert not track_hits_actor(_track("person", late), actor, gt)


def test_track_hits_actor_short_action_needs_all_boxes_in_span():
    gt = {f: (100, 100, 200, 300) for f in range(0, 16)}  # 0.5초짜리 행동
    actor = Actor(id1=1, kind="person", start_f=0, end_f=15)
    two = [(0.0, 100, 100, 200, 300), (200.0, 100, 100, 200, 300), (800.0, 0, 0, 1, 1)]
    assert track_hits_actor(_track("person", two), actor, gt)  # 구간 안 2개 모두 겹침
    one_bad = [(0.0, 100, 100, 200, 300), (200.0, 500, 500, 600, 700)]
    assert not track_hits_actor(_track("person", one_bad), actor, gt)  # 2개 중 1개만


def test_track_hits_actor_checks_kind():
    gt = {f: (100, 100, 200, 300) for f in range(0, 31)}
    bag = Actor(id1=2, kind="bag", start_f=0, end_f=30)
    boxes = [(ms, 100, 100, 200, 300) for ms in (0.0, 200.0, 400.0)]
    assert not track_hits_actor(_track("person", boxes), bag, gt)
    assert track_hits_actor(_track("suitcase", boxes), bag, gt)
