import json
import sys
from pathlib import Path

import pytest
from test_app_db import video

from app import db
from app.worker import main as worker
from app.worker import search_job
from app.worker.videos import scan


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def make_clip(tracks_file: Path) -> None:
    """tracks_file(cache/candidates/<영상>/tracks.json) 옆 cache/clip/<영상>에 빈 임베딩 색인을 만든다."""
    import numpy as np

    from app.worker.videos import clip_dir
    from cctv.clip_index import MODEL

    d = clip_dir(tracks_file)
    write(d / "index.json", {"source": "", "params": {"model": MODEL}, "rows": []})
    np.save(d / "embeddings.npy", np.zeros((0, 4), np.float16))


def test_scan_reads_recorder_and_meva_videos(tmp_path):
    rec = tmp_path / "hdd" / "000000" / "CH02.avi"
    rec.parent.mkdir(parents=True)
    rec.with_suffix(".smi").write_text("<SYNC Start=0><P>2026/11/03 00:00:00")
    meva = tmp_path / "hdd" / "2018-03-07.11-10-06.11-15-05.school.G336.r13.avi"
    cache = tmp_path / "cache"
    for key, src in (("000000", rec), ("2018-03-07.11-10-06.11-15-05.school.G336", meva)):
        write(cache / "candidates" / key / "tracks.json", {"tracks": []})
        write(cache / "motion" / f"{key}.json", {"source": str(src), "duration_ms": 300000})
    write(cache / "candidates" / "nomotion" / "tracks.json", {"tracks": []})

    videos, warnings = scan(cache)
    assert [(v["key"], v["camera"], v["start_at"], v["duration_s"]) for v in videos] == [
        ("000000", "CH02", "2026-11-03T00:00:00", 300.0),
        ("2018-03-07.11-10-06.11-15-05.school.G336", "G336", "2018-03-07T11:10:06", 300.0),
    ]
    assert videos[0]["tracks_file"] == str(cache / "candidates" / "000000" / "tracks.json")
    assert len(warnings) == 1 and "nomotion" in warnings[0]


def test_scan_keeps_video_without_start_time(tmp_path):
    cache = tmp_path / "cache"
    write(cache / "candidates" / "clip" / "tracks.json", {"tracks": []})
    write(cache / "motion" / "clip.json", {"source": str(tmp_path / "clip.avi")})
    videos, warnings = scan(cache)
    assert videos[0]["start_at"] is None and videos[0]["duration_s"] is None
    assert warnings == []  # 시작 시각을 모르면 영상 안 시간으로 표시하므로 문제가 아니다


def search(tmp_path) -> dict:
    return {"id": 1, "prompt": "물건을 내려놓는 사람", "threshold": 0.6, "max_photos": 300,
            "tracks": ["cache/candidates/000000/tracks.json"], "state_path": None}


def test_prepare_writes_rank_state(tmp_path, monkeypatch):
    monkeypatch.setattr(search_job, "MODEL", "m1")
    fields = search_job.prepare(search(tmp_path), tmp_path)
    state = json.loads(Path(fields["state_path"]).read_text())
    assert state["rank"] and state["status"] == "running"
    assert (state["prompt"], state["model"], state["threshold"], state["limit"]) == ("물건을 내려놓는 사람", "m1", 0.6, 300)
    assert state["tracks_files"] == ["cache/candidates/000000/tracks.json"]
    assert state["zones_dir"] == search_job.ZONES_DIR
    assert fields["state_path"].endswith("_물건을_내려놓는_사람.state.json")
    assert fields["log_path"] == fields["state_path"].removesuffix(".state.json") + ".log"


def test_start_resumes_with_stdin_closed(tmp_path, monkeypatch):
    seen = {}

    class FakePopen:
        def __init__(self, cmd, **kw):
            seen["cmd"], seen["kw"] = cmd, kw

    monkeypatch.setattr(search_job.subprocess, "Popen", FakePopen)
    search_job.start({"id": 7, "state_path": "s.state.json", "log_path": str(tmp_path / "s.log")})
    assert seen["cmd"] == [sys.executable, "-m", "scripts.search_run", "--resume", "s.state.json"]
    assert seen["kw"]["stdin"] == search_job.subprocess.DEVNULL
    assert seen["kw"]["env"]["CCTV_ASK_DIR"] == str(Path("outputs/ask/7"))  # 검색마다 질문 폴더를 나눈다


@pytest.mark.parametrize("rc, status, expect", [
    (0, "found", {"status": "done", "result": "found"}),
    (0, "not_found", {"status": "done", "result": "not_found"}),
    (1, "running", {"status": "error", "result": "running"}),
    (0, "running", {"status": "error", "result": "running"}),
])
def test_outcome(tmp_path, rc, status, expect):
    st, log = tmp_path / "s.state.json", tmp_path / "s.log"
    st.write_text(json.dumps({"status": status}))
    log.write_text("".join(f"줄 {i}\n" for i in range(30)))
    out = search_job.outcome({"state_path": str(st), "log_path": str(log)}, rc)
    assert {k: out[k] for k in expect} == expect
    if expect["status"] == "error":
        assert out["error"].startswith(f"종료 코드 {rc}") and "줄 29" in out["error"] and "줄 9\n" not in out["error"]


def test_launch_prepares_once(tmp_path, monkeypatch):
    con = db.connect(tmp_path / "app.sqlite")
    db.upsert_videos(con, [video("000000")])
    sid = db.add_search(con, "x", ["000000"], 0, 0.5)
    s = db.claim_search(con)
    calls = []
    monkeypatch.setattr(search_job, "prepare", lambda s: calls.append(s["id"]) or
                        {"model": "m", "state_path": "a.state.json", "log_path": "a.log"})
    monkeypatch.setattr(search_job, "start", lambda s: s["state_path"])
    assert worker.launch(con, s) == "a.state.json"
    # 작업자를 다시 띄우면 running이던 검색은 상태 파일이 있어 새로 만들지 않고 이어 간다
    again = db.running_searches(con)[0]
    assert again["state_path"] == "a.state.json"
    worker.launch(con, again)
    assert calls == [sid]


def test_scan_ready_needs_clip_index_and_camera_zones(tmp_path):
    cache, zones = tmp_path / "cache", tmp_path / "zones"
    for key in ("a", "b", "c"):
        write(cache / "candidates" / key / "tracks.json", {"tracks": []})
        write(cache / "motion" / f"{key}.json", {"source": str(tmp_path / f"{key}.avi")})
    for key in ("a", "b"):
        make_clip(cache / "candidates" / key / "tracks.json")
    for key in ("a", "c"):
        write(zones / f"{key}.json", {})  # 시작 시각·smi가 없는 파일은 카메라 이름이 영상 이름과 같다
    videos, _ = scan(cache, zones)
    assert {v["key"]: v["ready"] for v in videos} == {"a": 1, "b": 0, "c": 0}


def test_clip_index_from_other_model_is_not_ready(tmp_path):
    from app.worker.videos import clip_dir, is_ready

    tracks, zones = tmp_path / "cache" / "candidates" / "a" / "tracks.json", tmp_path / "zones"
    write(tracks, {"tracks": []})
    write(zones / "a.json", {})
    make_clip(tracks)
    assert is_ready(tracks, "a", zones)
    write(clip_dir(tracks) / "index.json", {"params": {"model": "다른 모델"}, "rows": []})
    assert not is_ready(tracks, "a", zones)  # 모델을 바꾸면 다시 만든다


def test_scan_sources_skips_mac_files_and_marks_same_names(tmp_path):
    from app.worker.videos import scan_sources

    for rel in ("000000/CH02.avi", "000000/._CH02.avi", "old/000000/CH02.avi", "clip.mp4", "notes.txt"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"x" * 10)
    for d in ("000000", "old/000000"):
        (tmp_path / d / "CH02.smi").write_text("<P>2026/11/03 00:00:00")
    out = {Path(s["path"]).relative_to(tmp_path).as_posix(): s for s in scan_sources([tmp_path])}
    assert set(out) == {"000000/CH02.avi", "old/000000/CH02.avi", "clip.mp4"}
    assert out["clip.mp4"]["key"] == "clip" and out["clip.mp4"]["start_at"] is None and not out["clip.mp4"]["conflict"]
    assert out["000000/CH02.avi"]["camera"] == "CH02" and out["000000/CH02.avi"]["start_at"] == "2026-11-03T00:00:00"
    assert "같은 이름(000000)" in out["000000/CH02.avi"]["conflict"]


def test_prep_command_passes_zone_options():
    from app.worker import prep_job

    video = {"key": "clip", "source": "/v/clip.mp4"}
    assert prep_job.command({"stage": "sweep"}, video) == [sys.executable, "-m", "scripts.prep_run", "sweep", "/v/clip.mp4"]
    z = prep_job.command({"stage": "zones"}, video)
    assert z[3:] == ["zones", "/v/clip.mp4", "--out", search_job.ZONES_DIR, "--model", search_job.MODEL]


class Done:
    def __init__(self, rc):
        self.rc = rc

    def poll(self):
        return self.rc


def test_check_prep_runs_stages_in_order_and_marks_ready(tmp_path, monkeypatch):
    from app.worker import prep_job

    con = db.connect(tmp_path / "app.sqlite")
    tracks, zones = tmp_path / "cache" / "candidates" / "clip" / "tracks.json", tmp_path / "zones"
    db.set_sources(con, [{"path": "/v/clip.mp4", "key": "clip", "camera": "clip", "start_at": None, "size_bytes": 1}])
    db.register_videos(con, ["/v/clip.mp4"])
    con.execute("UPDATE videos SET tracks_file = ?", (str(tracks),))
    monkeypatch.setattr(search_job, "ZONES_DIR", str(zones))
    ran = []
    monkeypatch.setattr(prep_job, "start", lambda job, video: (ran.append(job["stage"]) or Done(0), "x.log"))

    running: dict = {}
    for _ in range(6):
        worker.check_prep(con, running)  # 끝난 단계를 적고 다음 단계를 띄운다
    assert ran == ["motion", "sweep", "candidates", "track", "clip", "zones"]
    assert not db.get_video(con, "clip")["ready"]  # 구역 단계가 아직 도는 중

    write(tracks, {})
    make_clip(tracks)
    write(zones / "clip.json", {})
    worker.check_prep(con, running)  # 구역이 끝나 검색 가능해지고, 자세 단계를 띄운다
    assert db.get_video(con, "clip")["ready"] == 1 and ran[-1] == "pose"
    worker.check_prep(con, running)
    assert {j["status"] for j in db.prep_jobs_by_video(con)["clip"].values()} == {"done"}


def test_check_prep_stops_video_at_error(tmp_path, monkeypatch):
    from app.worker import prep_job

    con = db.connect(tmp_path / "app.sqlite")
    db.set_sources(con, [{"path": "/v/clip.mp4", "key": "clip", "camera": "clip", "start_at": None, "size_bytes": 1}])
    db.register_videos(con, ["/v/clip.mp4"])
    log = tmp_path / "x.log"
    log.write_text("Traceback: 망가진 영상\n")
    monkeypatch.setattr(prep_job, "start", lambda job, video: (Done(1), str(log)))
    running: dict = {}
    for _ in range(3):
        worker.check_prep(con, running)
    jobs = db.prep_jobs_by_video(con)["clip"]
    assert jobs["motion"]["status"] == "error" and "망가진 영상" in jobs["motion"]["error"]
    assert jobs["sweep"]["status"] == "queued"  # 앞 단계가 끝나지 않아 기다린다
    assert db.retry_video(con, "clip") == 1
    assert db.claim_prep_job(con)["stage"] == "motion"


def test_zones_skipped_when_camera_has_zones(tmp_path, monkeypatch):
    from app.worker import prep_job

    con = db.connect(tmp_path / "app.sqlite")
    tracks, zones = tmp_path / "cache" / "candidates" / "u" / "tracks.json", tmp_path / "zones"
    write(tracks, {})
    make_clip(tracks)
    write(zones / "CH02.json", {})
    monkeypatch.setattr(search_job, "ZONES_DIR", str(zones))
    db.set_sources(con, [{"path": "/v/u/CH02.avi", "key": "u", "camera": "CH02", "start_at": None, "size_bytes": 1}])
    db.register_videos(con, ["/v/u/CH02.avi"])
    con.execute("UPDATE videos SET tracks_file = ?", (str(tracks),))
    for j in list(db.prep_jobs_by_video(con)["u"].values())[:5]:
        db.update_prep_job(con, j["id"], status="done")
    monkeypatch.setattr(prep_job, "start", lambda job, video: pytest.fail("구역이 있으면 띄우지 않는다"))
    worker.check_prep(con, {})
    assert db.prep_jobs_by_video(con)["u"]["zones"]["status"] == "done"
    assert db.get_video(con, "u")["ready"] == 1


def test_shutdown_lock_holds_only_while_busy(monkeypatch):
    from app.worker import shutdown_lock

    started, killed = [], []

    class Proc:
        pid = 4321

        def poll(self):
            return None

        def wait(self):
            return 0

    monkeypatch.setattr(shutdown_lock.shutil, "which", lambda name: "/usr/bin/systemd-inhibit")
    monkeypatch.setattr(shutdown_lock.subprocess, "Popen", lambda cmd, **kw: started.append(cmd) or Proc())
    monkeypatch.setattr(shutdown_lock.os, "killpg", lambda pid, sig: killed.append(pid))
    lock = shutdown_lock.ShutdownLock()
    lock.hold(False)
    assert started == []
    lock.hold(True)
    lock.hold(True)  # 이미 걸려 있으면 다시 걸지 않는다
    assert len(started) == 1 and "--mode=block" in started[0]
    lock.hold(False)
    assert killed == [4321] and lock.proc is None


def test_shutdown_lock_gives_up_when_denied(monkeypatch):
    from app.worker import shutdown_lock

    started = []

    class Denied:
        pid = 1

        def poll(self):
            return 1  # Access denied 등으로 바로 끝났다

    monkeypatch.setattr(shutdown_lock.shutil, "which", lambda name: "/usr/bin/systemd-inhibit")
    monkeypatch.setattr(shutdown_lock.subprocess, "Popen", lambda cmd, **kw: started.append(cmd) or Denied())
    lock = shutdown_lock.ShutdownLock()
    lock.hold(True)
    lock.hold(True)  # 실패를 알리고 더는 시도하지 않는다
    lock.hold(True)
    assert len(started) == 1 and not lock.available


def fake_cache(cache: Path, key: str) -> None:
    write(cache / "motion" / f"{key}.json", {})
    write(cache / "sweep" / f"{key}.json", {})
    write(cache / "candidates" / key / "tracks.json", {})
    write(cache / "sheets" / key / "a.json", {})


def test_delete_keeps_server_original_and_other_videos(tmp_path, monkeypatch):
    from app.worker import videos

    cache, up = tmp_path / "cache", tmp_path / "uploads"
    original = tmp_path / "000000" / "CH02.avi"
    original.parent.mkdir()
    original.write_bytes(b"v")
    fake_cache(cache, "000000")
    fake_cache(cache, "010000")
    write(cache / "zones_terra" / "CH02.json", {})
    monkeypatch.setattr(worker, "remove_files", lambda v: videos.remove_files(v, cache, up))
    con = db.connect(tmp_path / "app.sqlite")
    db.upsert_videos(con, [video("000000") | {"source": str(original)}, video("010000")])
    db.request_delete(con, "000000")
    worker.delete_videos(con)
    assert db.get_video(con, "000000") is None and db.get_video(con, "010000")
    assert original.exists()
    assert not any(p.exists() for p in videos.cache_paths("000000", cache))
    assert (cache / "candidates" / "010000" / "tracks.json").exists()
    assert (cache / "zones_terra" / "CH02.json").exists()


def test_delete_removes_uploaded_original(tmp_path):
    from app.worker.videos import remove_files

    up = tmp_path / "uploads"
    with_smi = up / "CH02-20261210-141640" / "CH02.avi"
    plain = up / "clip-20261210-141640.avi"
    other = up / "other.avi"
    for f in (with_smi, with_smi.with_suffix(".smi"), plain, other):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"v")
    assert remove_files({"key": "a", "source": str(with_smi)}, tmp_path / "cache", up)
    assert not with_smi.parent.exists()
    assert remove_files({"key": "b", "source": str(plain)}, tmp_path / "cache", up)
    assert not plain.exists() and other.exists() and up.exists()


def test_delete_retries_later_when_files_fail(tmp_path, monkeypatch):
    con = db.connect(tmp_path / "app.sqlite")
    db.upsert_videos(con, [video("000000")])
    db.request_delete(con, "000000")

    def fail(v):
        raise OSError("권한 없음")

    monkeypatch.setattr(worker, "remove_files", fail)
    worker.delete_videos(con)
    assert db.get_video(con, "000000")["deleting"] == 1


def test_progress_reads_state_and_question(tmp_path):
    from cctv.ask import put_answer

    st = tmp_path / "s.state.json"
    write(st, {"threshold": 0.5, "answers": {"0": {"p": 0.9}, "1": {"p": 0.2}, "2": {}, "3": {"p": 0.7}},
               "scenes": [{"dense": [3]}],
               "usage": {"plan": {"calls": 1, "prompt_tokens": 100, "completion_tokens": 10},
                         "live": {"prompt_tokens": 1000, "completion_tokens": 50}}})
    s = {"id": 3, "state_path": str(st)}
    assert search_job.progress(s, tmp_path / "ask") == {
        "asking": None, "tier": None, "judged": 3, "hits": 2, "prompt_tokens": 1100, "completion_tokens": 60}
    q = tmp_path / "ask" / "3" / "20261210-090000-abcdef.json"
    write(q, {"text": "?", "options": ["a"], "multi": False, "default": None})
    write(tmp_path / "ask" / "4" / "other.json", {})  # 다른 검색의 질문은 보지 않는다
    assert search_job.progress(s, tmp_path / "ask")["asking"] == str(q)
    put_answer(q, [0])
    assert search_job.progress(s, tmp_path / "ask")["asking"] is None
    assert search_job.progress({"id": 3, "state_path": None}, tmp_path / "ask") == {"asking": None}


def test_check_searches_records_progress_then_outcome(tmp_path, monkeypatch):
    con = db.connect(tmp_path / "app.sqlite")
    db.upsert_videos(con, [video("000000")])
    sid = db.add_search(con, "x", ["000000"], 0, 0.5)
    s = db.claim_search(con)
    rc = [None]

    class P:
        def poll(self):
            return rc[0]

    monkeypatch.setattr(search_job, "progress", lambda s: {"judged": 30, "asking": "q.json"})
    monkeypatch.setattr(search_job, "outcome", lambda s, r: {"status": "done", "result": "found"})
    monkeypatch.setattr(db, "claim_search", lambda con: None)
    procs = {sid: (s, P())}
    worker.check_searches(con, procs)
    got = db.get_search(con, sid)
    assert (got["status"], got["judged"], got["asking"]) == ("running", 30, "q.json")
    rc[0] = 0
    worker.check_searches(con, procs)
    got = db.get_search(con, sid)
    assert (got["status"], got["result"], got["asking"]) == ("done", "found", None) and not procs


def test_sync_search_moves_questions_answers_and_photos(tmp_path, monkeypatch):
    from types import SimpleNamespace

    con = db.connect(tmp_path / "app.sqlite")
    db.upsert_videos(con, [video("000000"), video("clip", start=None)])
    sid = db.add_search(con, "x", ["000000", "clip"], 0, 0.5)
    s = db.claim_search(con) | {"state_path": str(tmp_path / "s.state.json")}
    monkeypatch.setattr(search_job, "ASK_ROOT", tmp_path / "ask")
    monkeypatch.setattr(worker, "search_tracks", lambda s: {
        "000000-001-1": SimpleNamespace(start_ms=61000, end_ms=63000),
        "clip-002-1": SimpleNamespace(start_ms=5000, end_ms=6000)})
    write(Path(s["state_path"]), {"threshold": 0.5, "items": [
        ["000000-001-1", "cache/sheets/000000/a.jpg", 0], ["clip-002-1", "cache/sheets/clip/b.jpg", 0]],
        "answers": {"0": {"p": 0.9, "reason": "있다", "subject": "yes", "attributes": [{"name": "든", "answer": "yes"}]},
                    "1": {}}, "chunks": [{"key": "t0:0"}], "usage": {}})
    q1 = tmp_path / "ask" / str(sid) / "a.json"
    write(q1, {"text": "찾았나요?", "options": ["찾았다", "없다"], "multi": False, "default": None,
               "data": {"kind": "hits", "photos": [0]}})
    worker.sync_search(con, s)
    q = db.open_question(con, sid)
    assert (q["kind"], q["data"]["photos"]) == ("hits", [0])
    photos = {p["idx"]: p for p in db.list_photos(con, sid)}
    assert photos[0]["label"] == "00:01:01–00:01:03" and photos[0]["p"] == 0.9
    assert photos[0]["answers"] == [{"name": "대상", "answer": "yes"}, {"name": "든", "answer": "yes"}]
    assert photos[1]["label"] == "+00:00:05–+00:00:06" and photos[1]["p"] is None
    got = db.get_search(con, sid)
    assert (got["asking"], got["tier"], got["judged"]) == (str(q1), 1, 2)

    # 웹에서 답하면 답 파일을 쓴다
    db.answer_question(con, q["id"], [1])
    worker.sync_search(con, s)
    assert json.loads(q1.with_suffix(".answer.json").read_text()) == [1] and not db.unwritten_answers(con, sid)
    assert db.get_search(con, sid)["asking"] is None

    # 명령으로 답한 질문도 옮겨 와 화면에서 닫힌다. 실패했던 사진이 점수를 받으면 고친다
    q2 = tmp_path / "ask" / str(sid) / "b.json"
    write(q2, {"text": "더 볼까요?", "options": ["보내기", "그만"], "multi": False, "default": None, "data": {"kind": "budget"}})
    q2.with_suffix(".answer.json").write_text("[0]")
    st = json.loads(Path(s["state_path"]).read_text())
    st["answers"]["1"] = {"p": 0.3, "reason": "다시 봄"}
    write(Path(s["state_path"]), st)
    worker.sync_search(con, s)
    assert db.open_question(con, sid) is None
    assert db.question_paths(con, sid)[str(q2)]["answered_by"] == "command"
    assert {p["idx"]: p["p"] for p in db.list_photos(con, sid)} == {0: 0.9, 1: 0.3}


def test_check_clips_cuts_browser_mp4(tmp_path, monkeypatch):
    import subprocess

    from app.worker import clips

    src = tmp_path / "v.avi"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=4:size=320x240:rate=10",
                    "-c:v", "libx264", str(src)], check=True)
    monkeypatch.setattr(clips, "OUT_DIR", tmp_path / "clips")
    con = db.connect(tmp_path / "app.sqlite")
    con.execute("INSERT INTO clips (search_id, idx, source, start_s, length_s, status, created_at) VALUES (1, 5, ?, 1, 2, 'queued', 'x')", (str(src),))
    con.execute("INSERT INTO clips (search_id, idx, source, start_s, length_s, status, created_at) VALUES (1, 6, '/없음.avi', 0, 2, 'queued', 'x')")
    running: dict = {}
    worker.check_clips(con, running)
    running["proc"].wait()
    worker.check_clips(con, running)  # 끝난 것을 적고 다음 것(원본 없음)을 가져간다
    a, b = db.get_clip(con, 1, 5), db.get_clip(con, 1, 6)
    assert a["status"] == "done" and a["path"] == str(tmp_path / "clips" / "1-5.mp4")
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_name,width",
                          "-of", "csv=p=0", a["path"]], capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == "h264,320" and abs(float(out[1]) - 2) < 0.3
    assert b["status"] == "error" and "원본 영상이 없습니다" in b["error"]


def test_delete_search_removes_only_its_own_files(tmp_path, monkeypatch):
    from app.worker import clips, finder_job

    out = tmp_path / "outputs"
    monkeypatch.setattr(search_job, "OUT_DIR", out / "rank")
    monkeypatch.setattr(search_job, "ASK_ROOT", out / "ask")
    monkeypatch.setattr(finder_job, "OUT_DIR", out / "finder")
    monkeypatch.setattr(clips, "OUT_DIR", out / "clips")
    con = db.connect(tmp_path / "app.sqlite")
    db.upsert_videos(con, [video("000000")])
    old, new, keep = (db.add_search(con, p, ["000000"], 0, 0.5) for p in ("a", "b", "c"))
    gone = [out / "rank" / f"t_a{x}" for x in (".state.json", ".json", ".md", ".maybe.md", ".sqlite", ".log")]
    gone += [out / "ask" / str(old) / "q.json", out / "clips" / f"{old}-4.mp4", out / "finder" / f"web-{new}" / "view.json"]
    stay = [out / "rank" / "t_ab.json", out / "ask" / str(keep) / "q.json", out / "clips" / f"{old}{old}-4.mp4",
            out / "finder" / f"web-{keep}" / "view.json", tmp_path / "cache" / "sheets" / "000000" / "p.jpg"]
    for f in gone + stay:
        write(f, {})
    db.update_search(con, old, status="done", state_path=str(out / "rank" / "t_a.state.json"))
    db.update_search(con, new, status="error", finder_dir=str(out / "finder" / f"web-{new}"))
    db.upsert_photos(con, old, [{"idx": 0, "seq": 0, "track_id": "t", "photo": str(stay[-1]), "p": 1, "reason": "", "label": "", "dense": 0}])
    db.add_question(con, old, "q", {"text": "?", "options": ["a"], "multi": False, "data": {}})
    for sid in (old, new):
        assert db.request_delete_search(con, sid) is None
    worker.delete_searches(con)
    assert not [f for f in gone if f.exists()] and all(f.exists() for f in stay)
    assert not (out / "ask" / str(old)).exists() and not (out / "finder" / f"web-{new}").exists()
    assert [s["id"] for s in db.list_searches(con)] == [keep]
    assert db.list_photos(con, old) == [] and db.question_paths(con, old) == {}


def test_delete_search_ignores_paths_outside_its_folders(tmp_path, monkeypatch):
    from app.worker import finder_job

    monkeypatch.setattr(search_job, "OUT_DIR", tmp_path / "rank")
    monkeypatch.setattr(finder_job, "OUT_DIR", tmp_path / "finder")
    write(tmp_path / "else" / "x.state.json", {})
    write(tmp_path / "finder" / "web-2" / "view.json", {})
    s = {"id": 987654, "state_path": str(tmp_path / "else" / "x.state.json"), "finder_dir": str(tmp_path / "finder" / "web-2")}
    assert search_job.files_of(s) == []


def test_delete_search_retries_later_when_files_fail(tmp_path, monkeypatch):
    con = db.connect(tmp_path / "app.sqlite")
    db.upsert_videos(con, [video("000000")])
    sid = db.add_search(con, "a", ["000000"], 0, 0.5)
    db.request_delete_search(con, sid)

    def fail(s):
        raise OSError("권한 없음")

    monkeypatch.setattr(search_job, "remove_files", fail)
    worker.delete_searches(con)
    assert db.get_search(con, sid)["deleting"] == 1
