from pathlib import Path

from cctv.finder import pose
from scripts import prep_run


def test_run_pose_scans_only_what_is_missing(tmp_path, monkeypatch):
    video = Path("/v/clip.avi")
    monkeypatch.setattr(pose, "POSE_DIR", tmp_path / "pose")
    monkeypatch.setattr("cctv.finder.photos.probe", lambda v: ((320, 180), 10_000.0))
    path = pose.pose_path("clip")
    pose.save(path, pose.merge(pose.load(path), [[0.0, [[0.9]]]], 0.0, 4000.0, 500.0))  # 검색이 훑어 둔 곳
    calls = []

    def fake_run_scan(src, todo, step, timeout_s):
        calls.append((src, todo, step))
        return [[4500.0, [[0.8]]], [5000.0, []]], 3.0

    monkeypatch.setattr(pose, "run_scan", fake_run_scan)
    msg = prep_run.run_pose(video, force=False)
    assert calls == [(video, [(4000.0, 10_000.0)], 500.0)]
    assert "표본 2개(사람 있음 1개)" in msg
    data = pose.load(path)
    assert pose.scanned(data, 500) == [(0.0, 10_000.0)] and [0.0, [[0.9]]] in data["samples"]
    assert prep_run.run_pose(video, force=False) == "있음"
    assert "pose" in prep_run.GPU_STAGES
