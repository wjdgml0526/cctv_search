import json

import cv2
import numpy as np
import pytest

from cctv.clip_index import ClipParams, save_index
from cctv.finder.photos import Scene
from cctv.finder.tools import (
    TOOLS,
    Workspace,
    interleave,
    percentile,
    ranked,
    scene_rows,
    zone_boxes,
)
from cctv.track import Track, TrackParams, save_tracks

VIDEO = "2018-03-07.11-10-01.11-15-01.bus.G506"
OTHER = "2018-03-07.11-15-01.11-20-01.bus.G506"


class FakeEncoder:
    def texts(self, texts):
        return np.array([[1.0, 0.0, 0.0]], np.float32)


def _clip(cache, video, rows, emb):
    save_index(cache / "clip" / video, rows, np.asarray(emb, np.float16), ClipParams(), "x")


@pytest.fixture
def ws(tmp_path):
    cache = tmp_path / "cache"
    src = tmp_path / f"{VIDEO}.r13.avi"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 5, (320, 180))
    for i in range(50):  # 10초
        vw.write(np.full((180, 320, 3), i * 4, np.uint8))
    vw.release()
    (cache / "motion").mkdir(parents=True)
    (cache / "motion" / f"{VIDEO}.json").write_text(json.dumps({"source": str(src)}))
    (cache / "sweep").mkdir()
    dets = [["person", 0.9, 1, 2, 3, 4, 0], ["car", 0.8, 1, 2, 3, 4, 1]]
    (cache / "sweep" / f"{VIDEO}.json").write_text(json.dumps({"samples": [[0, dets], [500, dets[:1]]]}))
    zones = tmp_path / "zones"
    zones.mkdir()
    (zones / "G506.json").write_text(json.dumps({"camera": "G506", "frame_size": [320, 180], "grid": [8, 6],
                                                "zones": [{"name": "문 앞", "desc": "d", "cells": ["A1", "B2"]}]}))
    rows = [[1000, "track", "t1", 0, 0, 10, 10], [2000, "track", "t1", 0, 0, 10, 10],  # 같은 트랙 4초 안: 하나로
            [1500, "track", "t2", 5, 5, 20, 20], [3000, "whole", "", 0, 0, 320, 180],
            [8000, "whole", "", 0, 0, 320, 180], [4000, "motion", "", 1, 1, 9, 9]]
    emb = [[0.9, 0.1, 0], [0.95, 0, 0], [0.5, 0.5, 0], [0.7, 0, 0], [0.1, 0, 0], [0.3, 0, 0]]
    _clip(cache, VIDEO, rows, emb)
    t1 = Track("t1", "person", 0.9, 0, 4000, True, "", 10, boxes=[(0.0, 0, 0, 40, 80), (2000.0, 100, 50, 140, 130)])
    save_tracks(cache / "candidates" / VIDEO / "tracks.json", [t1], TrackParams())
    return Workspace([VIDEO, OTHER], cache=cache, zones_dir=zones, encoder=FakeEncoder(), out_dir=tmp_path / "out")


def test_tool_schemas_are_strict():
    names = [t["name"] for t in TOOLS]
    assert names == ["overview", "look", "rank", "judge", "run_code", "scan_pose", "set_scope", "coverage",
                     "sample_gaps", "show", "ask", "set_mode", "finish"]
    for t in TOOLS:
        p = t["parameters"]
        assert p["additionalProperties"] is False and set(p["required"]) == set(p["properties"])


def test_overview_reports_video_zones_and_yolo(ws):
    o = ws.overview()
    a, b = o["videos"]
    assert a["video"] == VIDEO and a["camera"] == "G506" and a["start"].endswith("11:10:01")
    assert a["duration_s"] == 10.0 and a["frame_size"] == [320, 180]
    assert a["yolo_2fps_moving"] == {"person": 2} and a["yolo_2fps_static"] == {"car": 1}
    assert a["zones"] == [{"name": "문 앞", "desc": "d", "box": [0, 0, 80, 60]}]
    assert a["ready"] == ["tracks", "clip"]
    assert b == {"video": OTHER, "error": "전처리(motion)가 없다"}
    assert "틀릴 수" in o["note"]


def test_zone_boxes_wraps_cells():
    z = {"frame_size": [800, 600], "grid": [8, 6], "zones": [{"name": "a", "cells": ["A1", "C3"]}]}
    assert zone_boxes(z) == [{"name": "a", "desc": "", "box": [0, 0, 300, 300]}]


def test_look_makes_photos_and_checks_input(ws):
    res, ps = ws.look(VIDEO, [1000, 3000, 5000], "frame", [10, 10, 50, 50])
    assert res["photos"] == len(ps) == 1 and res["tokens"] == ps[0].tokens and res["times_ms"] == [1000, 3000, 5000]
    assert all((ws.out_dir / VIDEO).joinpath(p.path.split("/")[-1]).exists() for p in ps)
    _, again = ws.look(VIDEO, [5000, 1000, 3000], "frame", [10, 10, 50, 50])
    assert again[0].path == ps[0].path  # 순서가 달라도 같은 사진
    _, crop = ws.look(VIDEO, [2000], "crop", [10, 10, 50, 50])
    assert crop[0].shots[0].box == (10, 10, 50, 50)
    with pytest.raises(ValueError, match="범위"):
        ws.look("nope", [0], "frame", None)
    with pytest.raises(ValueError, match="8장"):
        ws.look(VIDEO, list(range(9)), "frame", None)
    with pytest.raises(ValueError, match="길이"):
        ws.look(VIDEO, [60_000], "frame", None)
    with pytest.raises(ValueError, match="box"):
        ws.look(VIDEO, [0], "crop", None)


def test_rank_track_nms_and_missing_index(ws):
    scenes, missing = ws.rank("a person", "track", None, None)
    assert missing == [OTHER]
    assert [(s.track, s.extra["at_ms"]) for s in scenes] == [("t1", 2000), ("t2", 1500)]  # t1의 1000은 빠진다
    s = scenes[0]
    assert (s.start_ms, s.end_ms, s.box, s.source) == (1000, 3000, (0, 0, 10, 10), "clip:track")
    assert s.extra["score"] == 1.0
    whole, _ = ws.rank("x", "whole", None, [VIDEO])
    assert [w.box for w in whole] == [None, None] and whole[0].extra["at_ms"] == 3000
    with pytest.raises(ValueError):
        ws.rank("x", "nope", None, None)


def test_rank_mix_interleaves_in_order(ws):
    mix, _ = ws.rank("x", "mix", ["whole", "motion", "track"], None)
    assert [s.source for s in mix] == ["clip:whole"] * 2 + ["clip:motion"] + ["clip:track"] * 2


def test_rank_percentile_is_across_videos(tmp_path, ws):
    _clip(ws.cache, OTHER, [[0, "whole", "", 0, 0, 1, 1]], [[1.0, 0, 0]])
    whole, missing = ws.rank("x", "whole", None, None)
    assert missing == [] and whole[0].video == OTHER and [w.extra["score"] for w in whole] == [1.0, 0.5, 0.0]


def test_helpers():
    assert list(percentile(np.array([3.0, 1.0, 2.0]))) == [1.0, 0.0, 0.5]
    a, b = Scene(VIDEO, 0, 1000), Scene(VIDEO, 5000, 6000)
    assert interleave({"x": [a, b], "y": [a]}, 1) == [a, b]
    assert ranked({}, np.zeros(3), "whole") == []
    rows = scene_rows([Scene(VIDEO, 0.4, 1000.6, box=(1, 2, 3, 4), track="t", extra={"score": 0.5, "sim": 1})])
    assert rows == [{"id": rows[0]["id"], "video": VIDEO, "start_ms": 0, "end_ms": 1001, "box": [1, 2, 3, 4],
                     "track": "t", "score": 0.5}]


def test_scene_photos_follow_the_track_and_fall_back_to_frame(ws):
    ps = ws.scene_photos(Scene(VIDEO, 0, 2000, box=(0, 0, 10, 10), track="t1"), "crop", 1000)
    assert [sh.box for p in ps for sh in p.shots] == [(0, 0, 40, 80), (0, 0, 40, 80), (100, 50, 140, 130)]
    assert all((ws.out_dir / VIDEO / p.path.split("/")[-1]).exists() for p in ps)
    assert all(p.single and len(p.shots) == 1 and p.cell == (320, 320) for p in ps)  # 순간마다 낱장
    whole = ws.scene_photos(Scene(VIDEO, 0, 2000), "crop", 50)  # 자를 곳이 없으면 화면 전체, 간격은 200ms 이상
    assert all(sh.box is None for p in whole for sh in p.shots)
    assert [sh.ms for p in whole for sh in p.shots][:2] == [0, 200]


def test_code_data_lists_only_this_search(ws, tmp_path):
    data = ws.code_data(None, tmp_path / "m")
    m = json.loads(data["/data/manifest.json"].read_text())
    assert list(m["videos"]) == [VIDEO]  # OTHER는 전처리가 없어 빠진다
    item = m["videos"][VIDEO]
    assert item["duration_ms"] == 10_000 and item["start"].endswith("11:10:01")
    assert item["tracks"] == f"/data/cache/candidates/{VIDEO}/tracks.json"
    assert data[item["video"]].name.startswith(VIDEO) and data[item["sweep"]].exists()
    assert ws.code_data(None, tmp_path / "m")["/data/manifest.json"] == data["/data/manifest.json"]
    with pytest.raises(ValueError):
        ws.code_data(["nope"], tmp_path / "m")


def test_code_scenes_validates(ws):
    ok, bad = ws.code_scenes([
        {"video": VIDEO, "start_ms": 1000, "end_ms": 3000, "box": [1, 2, 30, 40], "note": "a"},
        {"video": VIDEO, "start_ms": 9000, "end_ms": 99_000},  # 끝은 영상 길이로 자른다
        {"video": "nope", "start_ms": 0, "end_ms": 1},
        {"video": VIDEO, "start_ms": 5, "end_ms": 1},
        {"video": VIDEO, "start_ms": 0, "end_ms": 1, "box": [5, 5, 1, 1]},
        {"start_ms": 0},
    ], "code:c1")
    assert [(s.start_ms, s.end_ms, s.box, s.source) for s in ok] == [
        (1000, 3000, (1, 2, 30, 40), "code:c1"), (9000, 10_000, None, "code:c1")]
    assert ok[0].note == "a" and [b.split(":")[0] for b in bad] == ["2", "3", "4", "5"]


def test_overview_reports_prepared_pose(ws):
    from cctv.finder import pose

    data = pose.merge(pose.load(pose.pose_path(VIDEO, ws.pose_dir)), [[0.0, []]], 0.0, 5000.0, 500.0)
    pose.save(pose.pose_path(VIDEO, ws.pose_dir), pose.merge(data, [], 0.0, 2000.0, 250.0))
    a = ws.overview()["videos"][0]
    assert a["ready"] == ["tracks", "clip", "pose"]
    assert a["pose"] == {"scanned_ratio": {"250ms": 0.2, "500ms": 0.5}}  # 500ms 이하로 본 곳에 250ms도 든다


def test_scan_pose_rereads_file_in_lock(ws, monkeypatch):
    """잠금을 기다리는 동안 전처리가 훑어 저장했으면 그 구간은 다시 훑지 않고, 전처리 결과를 지우지 않는다."""
    from cctv.finder import pose, tools

    path = pose.pose_path(VIDEO, ws.pose_dir)
    real_lock = tools.gpu_lock

    def lock_after_prep():
        pose.save(path, pose.merge(pose.load(path), [[0.0, [[0.9]]]], 0.0, 4000.0, 500.0))  # 기다리는 동안 전처리
        return real_lock()

    calls = []
    monkeypatch.setattr(tools, "gpu_lock", lock_after_prep)
    monkeypatch.setattr(pose, "run_scan", lambda src, todo, step, timeout_s: (calls.append(todo) or [], 1.0))
    res, _ = ws.scan_pose({"videos": [VIDEO], "start_ms": 0, "end_ms": 8000, "step_ms": 500}, 60)
    assert calls == [[(4000.0, 8000.0)]]
    assert res["videos"][VIDEO]["scanned_now_s"] == 4.0
    data = pose.load(path)
    assert [0.0, [[0.9]]] in data["samples"] and pose.scanned(data, 500) == [(0.0, 8000.0)]
