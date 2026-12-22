import json
from pathlib import Path

from cctv.finder import pose
from cctv.finder.coverage import coverage, sample_gaps
from cctv.finder.photos import Scene

V = "2018-03-07.11-10-01.11-15-01.bus.G506"


class FakeWS:
    def __init__(self, tmp: Path, sweep=True):
        self.cache, self.pose_dir = tmp, tmp / "pose"
        if sweep:
            (tmp / "sweep").mkdir(exist_ok=True)
            (tmp / "sweep" / f"{V}.json").write_text("{}")

    def probe(self, v):
        return (320, 180), 60_000.0


def state(scope=None, scenes=(), sets=None, verdicts=None):
    return {"scope": scope, "scenes": {s.id: s.to_dict() for s in scenes}, "sets": sets or {},
            "verdicts": verdicts or {}, "shown": {}}


def scope(**kw):
    return {"videos": [V], "start_ms": None, "end_ms": None, "scan": "tracks", "step_ms": 500, "sets": ["a"],
            "gap_samples": 2, "criteria": ""} | kw


def test_no_scope_is_missing(tmp_path):
    assert coverage(state(), FakeWS(tmp_path))["missing"][0].startswith("set_scope")


def test_layers_and_missing(tmp_path):
    a, b = Scene(V, 1000, 3000), Scene(V, 10_000, 12_000)
    st = state(scope(), [a, b], {"a": [a.id, b.id]}, {a.id: {"answer": "no"}})
    c = coverage(st, FakeWS(tmp_path))
    v = c["videos"][V]
    assert v == {"range_s": 60.0, "scanned_s": 60.0, "caught": 2, "caught_s": 4.0, "judged": 1, "shown": 0}
    assert c["missing"] == ["범위 묶음에서 아직 판단하지 않은 장면 1개", "빈 구간 표본 판단 0/2개(예/아니오로 답한 것만 센다. sample_gaps → judge)"]
    other = tmp_path / "x"
    other.mkdir()
    no_sweep = coverage(st, FakeWS(other, sweep=False))
    assert no_sweep["missing"][0].endswith("훑지 않은 구간 60초(tracks)")


def test_pose_scan_counts_only_scanned_time(tmp_path):
    ws = FakeWS(tmp_path)
    d = pose.merge(pose.load(pose.pose_path(V, ws.pose_dir)), [], 0, 20_000, 500)
    pose.save(pose.pose_path(V, ws.pose_dir), d)
    c = coverage(state(scope(scan="pose", sets=[], gap_samples=0)), ws)
    assert c["videos"][V]["scanned_s"] == 20.0 and c["missing"] == [f"{V}: 훑지 않은 구간 40초(pose)"]
    c = coverage(state(scope(scan="pose", sets=[], gap_samples=0, end_ms=15_000)), ws)
    assert c["missing"] == []


def test_gaps_avoid_caught_scenes_and_bound(tmp_path):
    ws = FakeWS(tmp_path)
    a = Scene(V, 0, 50_000)
    st = state(scope(), [a], {"a": [a.id]}, {a.id: {"answer": "no"}})
    g = sample_gaps(st, ws, 5, "seed")
    assert len(g) == 5 and all(s.start_ms >= 50_000 and s.source == "gap" for s in g)  # 앞 51초는 덮였다
    assert [s.id for s in g] == [s.id for s in sample_gaps(st, ws, 5, "seed")]  # 같은 씨앗이면 같다
    st2 = state(scope(), [a, *g], {"a": [a.id], "gaps": [s.id for s in g]},
                {a.id: {"answer": "no"}} | {s.id: {"answer": "no"} for s in g})
    c = coverage(st2, ws)
    assert c["missing"] == [] and c["gaps"] == {"samples": 5, "hits": 0, "need": 2, "unsure": 0, "upper_95": 0.451}
    json.dumps(c)


def test_video_without_prep_is_reported(tmp_path):
    class Missing(FakeWS):
        def probe(self, v):
            if v == "other":
                raise FileNotFoundError(v)
            return super().probe(v)

    st = state(scope(videos=[V, "other"], sets=[], gap_samples=0))
    c = coverage(st, Missing(tmp_path))
    assert c["videos"]["other"] == {"error": "전처리가 없어 볼 수 없다"} and c["missing"][0].startswith("other:")
    assert len(sample_gaps(st, Missing(tmp_path), 3, "s")) == 3
