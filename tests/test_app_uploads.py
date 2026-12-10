from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import db
from app.web.main import app
from app.web.routes import uploads
from app.worker import main as worker

SMI = "<SAMI><BODY><SYNC Start=0><P>2026/12/07 06:00:00</SAMI>"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "app.sqlite")
    monkeypatch.setattr(uploads, "UPLOAD_DIR", tmp_path / "uploads")
    return TestClient(app)


def new(client, name="CH02.avi", size=10, smi_name=None, last_modified=1):
    r = client.post("/uploads", json={"name": name, "size": size, "last_modified": last_modified, "smi_name": smi_name})
    assert r.status_code == 200, r.text
    return r.json()


def put(client, uid, offset, data):
    return client.put(f"/uploads/{uid}?offset={offset}", content=data)


def test_final_path_names(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOAD_DIR", tmp_path)
    t = datetime(2026, 12, 10, 14, 5, 0)
    assert uploads.final_path("CH02.AVI", False, t) == tmp_path / "CH02-20261210-140500.avi"
    assert uploads.final_path("CH02.avi", True, t) == tmp_path / "CH02-20261210-140500" / "CH02.avi"
    assert uploads.final_path("B동 1층 <통로>.mp4", False, t).name == "B동_1층_통로-20261210-140500.mp4"
    (tmp_path / "CH02-20261210-140500.avi").write_bytes(b"x")
    assert uploads.final_path("CH02.avi", False, t).name == "CH02-20261210-140500-2.avi"


def test_rejects_non_video(client):
    r = client.post("/uploads", json={"name": "notes.txt", "size": 3, "last_modified": 1})
    assert r.status_code == 400 and "영상 파일만" in r.json()["detail"]
    r = client.post("/uploads", json={"name": "a.avi", "size": 3, "last_modified": 1, "smi_name": "a.txt"})
    assert r.status_code == 400


def test_chunks_resume_and_finish(client):
    s = new(client)
    assert (s["offset"], s["status"]) == (0, "uploading")
    assert put(client, s["id"], 0, b"01234").json()["offset"] == 5

    # 끊긴 뒤 같은 파일을 다시 고르면 같은 업로드와 받은 양을 돌려준다
    again = new(client)
    assert (again["id"], again["offset"]) == (s["id"], 5)

    bad = put(client, s["id"], 0, b"01234")  # 이미 받은 조각을 또 보냄
    assert bad.status_code == 409 and bad.json()["offset"] == 5
    assert put(client, s["id"], 5, b"56789012").status_code == 409  # 크기를 넘음

    done = put(client, s["id"], 5, b"56789").json()
    assert (done["offset"], done["status"]) == (10, "uploaded")
    with db.opened() as con:
        u = db.get_upload(con, s["id"])
    out = Path(u["path"])
    assert out.read_bytes() == b"0123456789" and out.parent == uploads.UPLOAD_DIR
    assert not uploads.part_path(s["id"]).exists()
    assert new(client)["id"] != s["id"]  # 다 올린 파일을 다시 고르면 새 업로드


def test_smi_goes_next_to_video(client):
    s = new(client, size=4, smi_name="CH02.smi")
    assert s["smi_received"] is False
    r = put(client, s["id"], 0, b"abcd")
    assert r.status_code == 409 and "smi" in r.json()["error"]  # smi보다 영상 끝이 먼저 오면 받지 않는다
    assert client.put(f"/uploads/{s['id']}/smi", content=SMI.encode()).status_code == 200
    assert new(client, size=4, smi_name="CH02.smi")["smi_received"] is True
    assert put(client, s["id"], 4, b"").json()["status"] == "uploaded"
    with db.opened() as con:
        out = Path(db.get_upload(con, s["id"])["path"])
    assert out.name == "CH02.avi" and out.with_suffix(".smi").read_text() == SMI
    assert out.parent.name.startswith("CH02-")


def test_cancel_removes_parts(client):
    s = new(client)
    put(client, s["id"], 0, b"012")
    assert client.post(f"/uploads/{s['id']}/cancel", follow_redirects=False).status_code == 303
    assert not uploads.part_path(s["id"]).exists()
    with db.opened() as con:
        assert db.get_upload(con, s["id"])["status"] == "canceled"


def finish(client, name="CH02.avi", smi=False):
    s = new(client, name=name, size=3, smi_name="CH02.smi" if smi else None, last_modified=len(name))
    if smi:
        client.put(f"/uploads/{s['id']}/smi", content=SMI.encode())
    put(client, s["id"], 0, b"abc")
    return s["id"]


def test_worker_registers_uploads(client):
    plain, rec = finish(client, "clip.mp4"), finish(client, "CH02.avi", smi=True)
    with db.opened() as con:
        worker.register_uploads(con)
        assert {db.get_upload(con, i)["status"] for i in (plain, rec)} == {"registered"}
        vs = {v["camera"]: v for v in db.list_videos(con)}
        assert vs["CH02"]["start_at"] == "2026-12-07T06:00:00"  # smi로 실제 시각과 카메라를 읽음
        assert vs["CH02"]["key"].startswith("CH02-")
        clip = next(v for c, v in vs.items() if c != "CH02")
        assert clip["start_at"] is None and clip["key"].startswith("clip-")
        assert len(db.prep_jobs_by_video(con)) == 2

    page = client.get("/videos")
    assert "clip-" in page.text and "기다림" in page.text  # 저장한 이름으로 보인다


def test_worker_marks_upload_error_and_page_offers_delete(client, monkeypatch):
    uid = finish(client)
    with db.opened() as con:
        u = db.get_upload(con, uid)
        db.upsert_videos(con, [{"key": Path(u["path"]).stem, "camera": "x", "source": "/other", "start_at": None,
                                "duration_s": None, "tracks_file": "t"}])
        worker.register_uploads(con)
        assert db.get_upload(con, uid)["status"] == "error"
    page = client.get("/videos")
    assert "등록하지 못했습니다" in page.text and "지우기" in page.text
    client.post(f"/uploads/{uid}/cancel")
    assert not Path(u["path"]).exists()


def test_paused_upload_shows_percent(client):
    s = new(client, size=10)
    put(client, s["id"], 0, b"0123")
    page = client.get("/videos")
    assert "받은 양 40%" in page.text and "다시 고르면 이어 올립니다" in page.text
