import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_app_worker import make_clip

from app import db
from app.web.main import app
from app.worker import main as worker
from app.worker import search_job, zones


def make_zone(zdir: Path, camera: str, names=("통로", "쓰레기 적치 공간"), tag=b"v1") -> None:
    zdir.mkdir(parents=True, exist_ok=True)
    (zdir / f"{camera}.json").write_text(json.dumps({
        "camera": camera, "model": "m", "zones": [{"name": n, "cells": ["A1"]} for n in names],
        "frames": ["000000@1000", "000000@2000", "010000@500"],
    }, ensure_ascii=False))
    for s in ("_frame.jpg", "_grid.jpg", "_overlay.jpg"):
        (zdir / f"{camera}{s}").write_bytes(tag)


@pytest.fixture
def zdir(tmp_path, monkeypatch):
    d = tmp_path / "zones"
    monkeypatch.setattr(search_job, "ZONES_DIR", str(d))
    monkeypatch.setattr(zones, "ZONES_DIR", str(d))
    return d


def test_scan_zones_skips_history(zdir):
    make_zone(zdir, "CH02")
    (zdir / "history" / "old").mkdir(parents=True)
    (zdir / "history" / "old" / "CH02.json").write_text("{}")
    [z] = zones.scan_zones()
    assert (z["camera"], z["names"], z["model"]) == ("CH02", ["통로", "쓰레기 적치 공간"], "m")
    assert z["overlay"].endswith("CH02_overlay.jpg")


def test_backup_and_restore(zdir):
    assert zones.backup("CH02") is None  # 처음 만들기는 보관할 게 없다
    make_zone(zdir, "CH02")
    saved = zones.backup("CH02")
    assert sorted(p.name for p in Path(saved).iterdir()) == sorted(f.name for f in zones.files_of(zdir, "CH02"))
    (zdir / "CH02_overlay.jpg").write_bytes(b"half")  # 다시 만들다 그림만 덮어쓰고 실패
    zones.restore("CH02", saved)
    assert (zdir / "CH02_overlay.jpg").read_bytes() == b"v1"
    zones.restore("CH02", None)  # 보관한 게 없으면 반쯤 만든 파일을 지운다
    assert not any(f.exists() for f in zones.files_of(zdir, "CH02"))


def test_command_rebuilds_with_all_videos(zdir):
    cmd = zones.command(["/v/a/CH02.avi", "/v/b/CH02.avi"])
    assert cmd[3:7] == ["zones", "/v/a/CH02.avi", "/v/b/CH02.avi", "--force"]
    assert cmd[-4:] == ["--out", str(zdir), "--model", search_job.MODEL]


class Proc:
    def __init__(self, rc):
        self.rc = rc

    def poll(self):
        return self.rc


def setup_camera(tmp_path, zdir, ready_tracks=True):
    con = db.connect(tmp_path / "app.sqlite")
    tracks = tmp_path / "cache" / "candidates" / "000000" / "tracks.json"
    if ready_tracks:
        tracks.parent.mkdir(parents=True, exist_ok=True)
        tracks.write_text("{}")
        make_clip(tracks)
    db.upsert_videos(con, [{"key": "000000", "camera": "CH02", "source": "/v/000000/CH02.avi", "start_at": None,
                            "duration_s": None, "tracks_file": str(tracks), "ready": 0}])
    return con


def test_check_zones_success_makes_videos_ready(tmp_path, zdir, monkeypatch):
    con = setup_camera(tmp_path, zdir)
    db.add_zone_job(con, "CH02")
    assert db.add_zone_job(con, "CH02") is None  # 이미 줄 서 있으면 또 넣지 않는다
    started = []
    monkeypatch.setattr(zones, "start", lambda job, src: (started.append(src) or Proc(0), str(tmp_path / "z.log")))
    running: dict = {}
    worker.check_zones(con, running)
    assert started == [["/v/000000/CH02.avi"]] and db.has_pending(con)
    make_zone(zdir, "CH02", names=("새 통로",))  # prep_run이 만든 셈
    worker.check_zones(con, running)
    job = db.latest_zone_jobs(con)["CH02"]
    assert job["status"] == "done" and job["backup"] is None
    assert db.get_zone(con, "CH02")["names"] == ["새 통로"]
    assert db.get_video(con, "000000")["ready"] == 1
    assert not db.has_pending(con)


def test_check_zones_failure_restores(tmp_path, zdir, monkeypatch):
    con = setup_camera(tmp_path, zdir)
    make_zone(zdir, "CH02")
    db.add_zone_job(con, "CH02")
    log = tmp_path / "z.log"
    log.write_text("OpenAIError: Missing credentials\n")
    monkeypatch.setattr(zones, "start", lambda job, src: (Proc(1), str(log)))
    running: dict = {}
    worker.check_zones(con, running)
    (zdir / "CH02_overlay.jpg").write_bytes(b"half")
    worker.check_zones(con, running)
    job = db.latest_zone_jobs(con)["CH02"]
    assert job["status"] == "error" and "Missing credentials" in job["error"]
    assert (zdir / "CH02_overlay.jpg").read_bytes() == b"v1"
    assert Path(job["backup"]).is_dir()


def test_resumed_job_keeps_first_backup(tmp_path, zdir, monkeypatch):
    con = setup_camera(tmp_path, zdir)
    make_zone(zdir, "CH02")
    db.add_zone_job(con, "CH02")
    monkeypatch.setattr(zones, "start", lambda job, src: (Proc(None), "z.log"))
    worker.check_zones(con, {})
    first = db.latest_zone_jobs(con)["CH02"]["backup"]
    assert db.requeue_running_zone_jobs(con) == 1  # 작업자가 꺼졌다 다시 뜸
    monkeypatch.setattr(zones, "backup", lambda cam: pytest.fail("다시 보관하면 반쯤 만든 파일을 보관하게 된다"))
    worker.check_zones(con, {})
    assert db.latest_zone_jobs(con)["CH02"]["backup"] == first


@pytest.fixture
def client(tmp_path, zdir, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "app.sqlite")
    make_zone(zdir, "CH02")
    with db.opened() as con:
        db.upsert_videos(con, [
            {"key": "000000", "camera": "CH02", "source": "/v/000000/CH02.avi", "start_at": None,
             "duration_s": None, "tracks_file": "t"},
            {"key": "clip", "camera": "clip", "source": "/v/clip.mp4", "start_at": None,
             "duration_s": None, "tracks_file": "t", "ready": 0},
        ])
        db.set_zones(con, zones.scan_zones())
    return TestClient(app)


def test_page_shows_zone_cards(client):
    page = client.get("/videos").text
    assert "카메라별 구역" in page and "쓰레기 적치 공간" in page and "구역 2개" in page
    assert "/zones/CH02/overlay.jpg" in page and "다시 만들기" in page
    assert "구역 없음" in page and ">만들기<" in page  # clip은 구역이 없다
    assert client.get("/zones/CH02/overlay.jpg").content == b"v1"
    assert client.get("/zones/clip/overlay.jpg").status_code == 404


def test_rebuild_queues_and_polls(client):
    assert client.post("/zones/CH02/rebuild", follow_redirects=False).status_code == 303
    page = client.get("/videos").text
    assert "다시 만들기 기다림" in page and 'hx-trigger="every 3s"' in page


def test_rebuild_blocked_while_search_runs(client):
    with db.opened() as con:
        sid = db.add_search(con, "x", ["000000"], 0, 0.5)
        db.claim_search(con)
    page = client.get("/videos").text
    assert "도는 검색이 있어" in page
    r = client.post("/zones/CH02/rebuild")
    assert r.status_code == 400 and "검색이 끝난 뒤" in r.text
    with db.opened() as con:
        assert db.latest_zone_jobs(con) == {}
        db.update_search(con, sid, status="done")
        assert db.cameras_in_running_searches(con) == set()
