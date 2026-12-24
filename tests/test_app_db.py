import sqlite3

import pytest

from app import db


def video(key, camera="CH02", start="2026-11-03T00:00:00"):
    return {"key": key, "camera": camera, "source": f"/hdd/{key}/CH02.avi", "start_at": start,
            "duration_s": 3598.9, "tracks_file": f"cache/candidates/{key}/tracks.json"}


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "app.sqlite")
    db.upsert_videos(c, [video("000000"), video("010000", start="2026-11-03T01:00:00")])
    yield c
    c.close()


def test_upsert_videos_updates_existing(con):
    db.upsert_videos(con, [video("000000", camera="CH03")])
    vs = db.list_videos(con)  # 카메라 → 시작 시각 순
    assert [(v["key"], v["camera"]) for v in vs] == [("010000", "CH02"), ("000000", "CH03")]


def test_add_search_records_tracks_in_order(con):
    sid = db.add_search(con, "물건을 내려놓는 사람", ["010000", "000000", "010000"], 0, 0.5)
    s = db.get_search(con, sid)
    assert s["status"] == "queued"
    assert s["videos"] == ["010000", "000000"]
    assert s["tracks"] == ["cache/candidates/010000/tracks.json", "cache/candidates/000000/tracks.json"]


def test_add_search_rejects_unknown_video(con):
    with pytest.raises(ValueError, match="999999"):
        db.add_search(con, "x", ["000000", "999999"], 0, 0.5)
    assert con.execute("SELECT count(*) FROM searches").fetchone()[0] == 0


def test_claim_takes_oldest_queued_once(con):
    a = db.add_search(con, "a", ["000000"], 0, 0.5)
    b = db.add_search(con, "b", ["000000"], 0, 0.5)
    assert db.claim_search(con)["id"] == a
    assert db.claim_search(con)["id"] == b
    assert db.claim_search(con) is None
    assert [s["id"] for s in db.running_searches(con)] == [a, b]


def test_claim_from_two_connections_never_shares(tmp_path):
    path = tmp_path / "app.sqlite"
    one, two = db.connect(path), db.connect(path)
    db.upsert_videos(one, [video("000000")])
    db.add_search(one, "a", ["000000"], 0, 0.5)
    got = [db.claim_search(one), db.claim_search(two)]
    assert sum(g is not None for g in got) == 1


def test_update_search(con):
    sid = db.add_search(con, "a", ["000000"], 0, 0.5)
    db.update_search(con, sid, status="done", result="found")
    s = db.get_search(con, sid)
    assert (s["status"], s["result"]) == ("done", "found")


def test_opened_closes(tmp_path):
    with db.opened(tmp_path / "app.sqlite") as c:
        c.execute("SELECT 1")
    with pytest.raises(sqlite3.ProgrammingError):
        c.execute("SELECT 1")


def src(path, key, conflict=None):
    return {"path": path, "key": key, "camera": "CH02", "start_at": None, "size_bytes": 1, "conflict": conflict}


def test_old_videos_table_gets_ready_column(tmp_path):
    path = tmp_path / "app.sqlite"
    old = sqlite3.connect(path)
    old.execute("""CREATE TABLE videos (key TEXT PRIMARY KEY, camera TEXT NOT NULL, source TEXT NOT NULL,
                   start_at TEXT, duration_s REAL, tracks_file TEXT NOT NULL, updated_at TEXT NOT NULL)""")
    old.execute("INSERT INTO videos VALUES ('000000', 'CH02', '/v', NULL, NULL, 't', 'now')")
    old.commit()
    old.close()
    c = db.connect(path)
    assert db.list_videos(c, ready_only=True)[0]["key"] == "000000"  # 예전 표의 영상은 전처리가 끝난 것


def test_register_queues_all_stages_and_hides_from_search(con):
    db.set_sources(con, [src("/v/a/CH02.avi", "a"), src("/v/000000/CH02.avi", "000000")])
    # /v/000000은 이미 넣은 /hdd/000000과 다른 파일인데 이름만 같아 고를 수 없다
    assert [(s["key"], bool(s["conflict"])) for s in db.new_sources(con)] == [("000000", True), ("a", False)]
    assert db.register_videos(con, ["/v/a/CH02.avi"]) == ["a"]
    assert [s["key"] for s in db.new_sources(con)] == ["000000"]
    v = db.get_video(con, "a")
    assert (v["ready"], v["tracks_file"]) == (0, "cache/candidates/a/tracks.json")
    assert list(db.prep_jobs_by_video(con)["a"]) == list(db.PREP_STAGES)
    assert "a" not in [x["key"] for x in db.list_videos(con, ready_only=True)]
    with pytest.raises(ValueError, match="전처리가 끝난 영상이 아니다"):
        db.add_search(con, "x", ["a"], 0, 0.5)


def test_new_sources_hides_registered_file(con):
    db.set_sources(con, [src("/hdd/000000/CH02.avi", "000000")])
    assert db.new_sources(con) == []  # video("000000")의 source와 같은 파일


def test_register_rejects_conflict_and_keeps_nothing(con):
    db.set_sources(con, [src("/v/ok.avi", "ok"), src("/v/bad.avi", "bad", conflict="같은 이름")])
    with pytest.raises(ValueError, match="같은 이름"):
        db.register_videos(con, ["/v/ok.avi", "/v/bad.avi"])
    assert db.get_video(con, "ok") is None and db.prep_jobs_by_video(con) == {}


def test_claim_prep_waits_for_previous_stage(con):
    db.set_sources(con, [src("/v/a.avi", "a"), src("/v/b.avi", "b")])
    db.register_videos(con, ["/v/a.avi", "/v/b.avi"])
    first = db.claim_prep_job(con)
    assert (first["video_key"], first["stage"]) == ("a", "motion")
    second = db.claim_prep_job(con)  # a의 sweep은 motion이 안 끝나 못 가져간다
    assert (second["video_key"], second["stage"]) == ("b", "motion")
    assert db.claim_prep_job(con) is None
    db.update_prep_job(con, first["id"], status="done")
    assert db.claim_prep_job(con)["stage"] == "sweep"
    assert db.requeue_running_prep(con) == 2


def test_ensure_prep_jobs_for_unready_video_without_jobs(con):
    db.upsert_videos(con, [video("z") | {"ready": 0}])
    assert db.ensure_prep_jobs(con) == ["000000", "010000", "z"]  # 검색 가능한 두 영상에는 자세 단계만
    jobs = db.prep_jobs_by_video(con)
    assert list(jobs["z"]) == list(db.PREP_STAGES)
    assert list(jobs["000000"]) == ["pose"] and jobs["000000"]["pose"]["status"] == "queued"
    assert db.ensure_prep_jobs(con) == []


def test_pose_stage_for_ready_video_runs_without_earlier_stages(con):
    """검색 가능한 영상(예전에 명령으로 전처리해 단계 줄이 없는 영상)도 자세 단계를 바로 가져간다."""
    assert db.ensure_prep_jobs(con) == ["000000", "010000"]
    job = db.claim_prep_job(con)
    assert (job["video_key"], job["stage"]) == ("000000", "pose")
    db.update_prep_job(con, job["id"], status="done")
    assert db.get_video(con, "000000")["ready"] == 1
    con.execute("UPDATE videos SET deleting = 1 WHERE key = '010000'")
    con.execute("DELETE FROM prep_jobs WHERE video_key = '010000'")
    assert db.ensure_prep_jobs(con) == []  # 지우는 중인 영상에는 세우지 않는다


def test_ensure_prep_jobs_adds_new_stage_to_old_video(con):
    """단계가 새로 생기면(clip) 예전에 다 끝난 영상에도 그 단계만 세운다."""
    db.upsert_videos(con, [video("old") | {"ready": 0}])
    old = [s for s in db.PREP_STAGES if s != "clip"]
    con.executemany(
        "INSERT INTO prep_jobs (video_key, seq, stage, status, created_at) VALUES ('old', ?, ?, 'done', '')",
        list(enumerate(old)),
    )
    assert db.ensure_prep_jobs(con) == ["000000", "010000", "old"]
    jobs = db.prep_jobs_by_video(con)["old"]
    assert jobs["clip"]["status"] == "queued"
    assert db.claim_prep_job(con)["stage"] == "clip"  # 먼저 줄 선 자세 단계보다 앞선다
    assert db.ensure_prep_jobs(con) == []


def test_has_pending_skips_stages_stuck_behind_error(con):
    assert not db.has_pending(con)
    sid = db.add_search(con, "x", ["000000"], 0, 0.5)
    assert db.has_pending(con)  # 줄 선 검색
    db.update_search(con, sid, status="done")
    assert not db.has_pending(con)

    db.set_sources(con, [{"path": "/v/clip.mp4", "key": "clip", "camera": "clip", "start_at": None, "size_bytes": 1}])
    db.register_videos(con, ["/v/clip.mp4"])
    assert db.has_pending(con)  # 줄 선 전처리
    job = db.claim_prep_job(con)
    db.update_prep_job(con, job["id"], status="error")
    assert not db.has_pending(con)  # 뒤 단계는 queued로 남지만 저절로 돌지 않는다


def test_request_delete_blocks_while_in_use(con):
    sid = db.add_search(con, "x", ["000000"], 0, 0.5)
    assert "검색(#" in db.request_delete(con, "000000")
    db.update_search(con, sid, status="done")
    con.execute("INSERT INTO prep_jobs (video_key, seq, stage, status, created_at) VALUES ('000000', 0, 'motion', 'running', 'x')")
    assert "전처리가 진행 중" in db.request_delete(con, "000000")
    con.execute("DELETE FROM prep_jobs")
    db.add_zone_job(con, "CH02")
    assert "구역을 다시 만드는 중" in db.request_delete(con, "000000")
    assert db.get_video(con, "000000")["deleting"] == 0
    assert "없습니다" in db.request_delete(con, "999999")


def test_request_delete_drops_queued_stages_and_hides_video(con):
    con.execute("INSERT INTO prep_jobs (video_key, seq, stage, status, created_at) VALUES ('000000', 4, 'zones', 'queued', 'x')")
    assert db.request_delete(con, "000000") is None
    assert db.claim_prep_job(con) is None
    assert [v["key"] for v in db.list_videos(con, ready_only=True)] == ["010000"]
    assert [v["key"] for v in db.videos_of_camera(con, "CH02")] == ["010000"]
    with pytest.raises(ValueError):
        db.add_search(con, "x", ["000000"], 0, 0.5)
    assert db.has_pending(con)
    assert [v["key"] for v in db.videos_to_delete(con)] == ["000000"]


def test_forget_video_removes_rows(con):
    db.set_sources(con, [src("/hdd/000000/CH02.avi", "000000")])
    db.forget_video(con, "000000", source_removed=True)
    assert db.get_video(con, "000000") is None
    assert con.execute("SELECT count(*) FROM sources").fetchone()[0] == 0


def test_is_uploaded(tmp_path):
    up = tmp_path / "uploads"
    assert db.is_uploaded(str(up / "a.avi"), up)
    assert db.is_uploaded(str(up / "CH02-1" / "CH02.avi"), up)
    assert not db.is_uploaded(str(up), up)
    assert not db.is_uploaded(str(tmp_path / "000000" / "CH02.avi"), up)


def test_resume_only_errored_search(con):
    sid = db.add_search(con, "x", ["000000"], 0, 0.5)
    assert not db.resume_search(con, sid)
    db.update_search(con, sid, status="error", error="망가짐", result="running", state_path="a.state.json")
    assert db.resume_search(con, sid)
    s = db.claim_search(con)
    assert s["id"] == sid and s["state_path"] == "a.state.json" and s["error"] is None


def _photos(con, sid):
    rows = [
        {"idx": 0, "seq": 0, "track_id": "000000-001-1", "photo": "a.jpg", "p": 0.4, "reason": "", "answers": [], "label": "", "dense": 0,
         "video": "000000", "start_ms": 30000, "end_ms": 34000},
        {"idx": 1, "seq": 1, "track_id": "000000-001-1", "photo": "b.jpg", "p": 0.9, "reason": "", "answers": [], "label": "", "dense": 0,
         "video": "000000", "start_ms": 30000, "end_ms": 34000},
        {"idx": 2, "seq": 2, "track_id": "000000-002-1", "photo": "c.jpg", "p": 0.7, "reason": "", "answers": [], "label": "", "dense": 1,
         "video": "000000", "start_ms": 2000, "end_ms": 4000},
        {"idx": 3, "seq": 3, "track_id": "000000-003-1", "photo": "d.jpg", "p": None, "reason": "", "answers": [], "label": "", "dense": 0},
    ]
    db.upsert_photos(con, sid, rows)


def test_confirmed_and_best_per_track(con):
    sid = db.add_search(con, "x", ["000000"], 0, 0.5)
    _photos(con, sid)
    assert [p["idx"] for p in db.best_per_track(con, sid)] == [1, 2, 3]
    q = {"text": "?", "options": ["a", "b", "c"], "multi": False, "default": None}
    db.add_question(con, sid, "h.json", q | {"data": {"kind": "hits", "photos": [1]}})
    db.add_question(con, sid, "m.json", q | {"data": {"kind": "maybe", "scenes": [[0, 2]]}})
    db.add_question(con, sid, "n.json", q | {"data": {"kind": "hits", "photos": [3]}})
    paths = db.question_paths(con, sid)
    db.answer_question(con, paths["h.json"]["id"], [0])
    db.answer_question(con, paths["m.json"]["id"], [0])
    db.answer_question(con, paths["n.json"]["id"], [1])  # "없다"는 확인한 장면이 아니다
    assert [p["idx"] for p in db.confirmed_photos(con, sid)] == [1, 2, 0]


def test_request_clip_centers_on_track(con):
    sid = db.add_search(con, "x", ["000000"], 0, 0.5)
    _photos(con, sid)
    c = db.request_clip(con, sid, 1)
    assert (c["source"], c["start_s"], c["length_s"], c["status"]) == ("/hdd/000000/CH02.avi", 22.0, 20.0, "queued")
    assert db.request_clip(con, sid, 2)["start_s"] == 0.0  # 영상 처음보다 앞으로 가지 않는다
    assert db.request_clip(con, sid, 3) == "원본 영상을 찾을 수 없습니다."
    assert db.has_pending(con)
    got = db.claim_clip(con)
    db.update_clip(con, got["id"], status="error", error="x")
    assert db.request_clip(con, sid, 1)["status"] == "queued"  # 오류였으면 다시 줄 세운다
    db.update_clip(con, got["id"], status="done", path="o.mp4")
    assert db.request_clip(con, sid, 1)["status"] == "done"  # 다 자른 것은 그대로


def test_request_delete_search_blocks_running_and_hides_others(con):
    sid = db.add_search(con, "x", ["000000"], 0, 0.5)
    assert "없는" in db.request_delete_search(con, 999)
    db.update_search(con, sid, status="running")
    assert "끝난 뒤" in db.request_delete_search(con, sid)
    db.update_search(con, sid, status="queued")
    assert db.request_delete_search(con, sid) is None
    assert db.list_searches(con) == [] and db.claim_search(con) is None  # 대기 중이던 것은 돌지 않는다
    assert db.request_delete(con, "000000") is None  # 지우는 검색은 영상 지우기를 막지 않는다
    db.update_search(con, sid, status="error")
    assert not db.resume_search(con, sid)
    assert db.has_pending(con)


def test_search_with_running_clip_waits(con):
    sid = db.add_search(con, "x", ["000000"], 0, 0.5)
    db.update_search(con, sid, status="done")
    for idx, status in ((1, "running"), (2, "queued")):
        con.execute("INSERT INTO clips (search_id, idx, source, start_s, length_s, status, created_at) VALUES (?, ?, 'a', 0, 20, ?, '')",
                    (sid, idx, status))
    db.request_delete_search(con, sid)
    assert db.get_clip(con, sid, 2) is None and db.searches_to_delete(con) == []
    db.update_clip(con, db.get_clip(con, sid, 1)["id"], status="done")
    assert [s["id"] for s in db.searches_to_delete(con)] == [sid]
