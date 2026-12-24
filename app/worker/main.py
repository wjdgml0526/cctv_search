"""작업자: DB에 줄 선 검색과 전처리를 가져가 돌린다.

실행(프로젝트 폴더에서): uv run --env-file .env python cctv_search.py serve  (웹과 함께 띄운다)

- 검색 줄: 동시에 MAX_SEARCHES개까지. 새 검색의 판단이 로컬 Qwen3.6(CCTV_JUDGE=qwen)이면 판단 묶음 동안 GPU를
  쓴다. GPU를 크게 쓰는 일(판단 묶음, 자세 훑기, GPU run_code, 전처리 GPU 단계)은 GPU 잠금(cctv/finder/gpu.py)으로
  한 번에 하나씩 한다.
- 전처리 줄: 한 번에 하나(GPU를 쓴다). 영상마다 단계(움직임 → 사람·물건 → 합치기 → 사진 → 구역 → 자세)를 차례로 돈다.
  구역까지 끝나면 검색할 수 있고, 자세(0.5초 간격 YOLO 자세, 1시간 영상에 약 3분)는 그 뒤에 이어 만든다.
  이미 검색 가능한 영상에도 자세 단계가 없으면 세운다(db.ensure_prep_jobs).
- 시작할 때와 몇 분마다 cache/와 서버 폴더를 훑어 videos·sources 표를 채운다.
- 브라우저로 다 올라간 파일은 바로 등록하고 전처리를 줄 세운다.
- 작업자가 꺼졌다 다시 뜨면 running이던 검색은 상태 파일에서 이어 가고, 하다 만 전처리 단계는 다시 한다.
  그래서 작업자는 한 번에 하나만 띄운다(둘이면 같은 검색을 둘 다 이어 간다).
- 구역 줄: 영상 관리에서 누른 구역 다시 만들기를 한 번에 하나씩 돌린다(terra 호출, GPU 안 씀).
- 지우기: 영상 관리에서 지우기를 누른 영상의 파일을 지우고 표에서 뺀다.
- 검색 지우기: 검색 목록에서 지우기를 누른 검색이 만든 파일을 지우고 기록을 뺀다(원본 영상과 cache/는 남긴다).
- 영상 자르기: 결과 화면에서 "영상 보기"를 누른 장면을 한 번에 하나씩 자른다(ffmpeg, 몇 초).
- 새 검색(engine=finder)은 finder_job.py가 맡는다. 사람에게 물을 때는 프로세스가 끝나 있고(procs에 None),
  답이 오면 그 답으로 다시 띄운다. 기다리는 검색은 MAX_SEARCHES에 세지 않는다.
- 검색·전처리·구역 작업이 남아 있는 동안은 서버 재부팅을 막는다(shutdown_lock.py).
"""

import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from app import db
from app.worker import clips, finder_job, prep_job, search_job, zones
from app.worker.shutdown_lock import ShutdownLock
from app.worker.videos import is_ready, remove_files, scan, scan_sources, source_info

MAX_SEARCHES = 4
POLL_S = 2.0
SCAN_EVERY_S = 300.0
CHILD_STOP_S = 10.0  # 끌 때 자식 프로세스를 기다리는 시간(serve는 작업자를 20초 기다린다)


def sync(con) -> None:
    """cache/와 서버 폴더를 훑어 표를 맞추고, 전처리가 안 끝난 영상은 단계를 세운다."""
    videos, warnings = scan(zones_dir=Path(search_job.ZONES_DIR))
    db.upsert_videos(con, videos)
    db.set_sources(con, scan_sources())
    db.set_zones(con, zones.scan_zones())
    for w in warnings:
        print(f"영상: {w}", flush=True)
    if added := db.ensure_prep_jobs(con):
        print(f"전처리를 줄 세움: {', '.join(added)}", flush=True)
    print(f"영상 {len(videos)}개(검색 가능 {sum(v['ready'] for v in videos)}개)", flush=True)


def register_uploads(con) -> None:
    """다 올라간 파일을 등록하고 전처리를 줄 세운다. 등록할 수 없으면(이름이 겹침 등) 이유를 남긴다."""
    for u in con.execute("SELECT * FROM uploads WHERE status = 'uploaded'").fetchall():
        try:
            db.add_source(con, source_info(Path(u["path"])))
            db.register_videos(con, [u["path"]])
        except (ValueError, OSError) as e:
            db.update_upload(con, u["id"], status="error", error=str(e))
            print(f"[업로드] {u['name']} 등록 실패: {e}", flush=True)
            continue
        db.update_upload(con, u["id"], status="registered")
        print(f"[업로드] {u['name']} 등록 → 전처리 줄 세움", flush=True)


def delete_videos(con) -> None:
    """지우기를 누른 영상. 파일을 먼저 지우고 줄을 뺀다(줄부터 빼면 다음 훑기에 다시 들어온다)."""
    for v in db.videos_to_delete(con):
        try:
            removed = remove_files(v)
        except OSError as e:
            print(f"[지우기] {v['key']} 실패, 다음에 다시 함: {e}", flush=True)
            continue
        db.forget_video(con, v["key"], removed)
        print(f"[지우기] {v['key']}{' (원본 포함)' if removed else ''}", flush=True)


def delete_searches(con) -> None:
    """지우기를 누른 검색. 파일을 먼저 지우고 기록을 뺀다(실패하면 다음에 다시 한다)."""
    for s in db.searches_to_delete(con):
        try:
            search_job.remove_files(s)
        except OSError as e:
            print(f"[검색 지우기] {s['id']} 실패, 다음에 다시 함: {e}", flush=True)
            continue
        db.forget_search(con, s["id"])
        print(f"[검색 지우기] {s['id']}", flush=True)


def launch(con, search: dict):
    if search.get("engine") == "finder":
        return launch_finder(con, search)
    if not search["state_path"]:
        fields = search_job.prepare(search)
        db.update_search(con, search["id"], **fields)
        search |= fields
    print(f"[검색 {search['id']}] 시작: {search['prompt']} → {search['log_path']}", flush=True)
    return search_job.start(search)


def launch_finder(con, s: dict):
    """새 검색을 띄운다. 답을 기다리는 중이면 띄우지 않고 None(답이 오면 check_finder가 띄운다)."""
    if not s.get("finder_dir"):
        fields = finder_job.prepare(s)
        db.update_search(con, s["id"], **fields)
        s |= fields
    view = finder_job.read_view(s)
    if view and view.get("question"):
        if q := finder_job.answered(con, s):
            db.mark_written(con, q["id"])
            print(f"[검색 {s['id']}] 답을 받아 이어 감", flush=True)
            return finder_job.start(s, finder_job.reply_of(q))
        return None
    print(f"[검색 {s['id']}] 새 검색 시작: {s['prompt']} → {s['log_path']}", flush=True)
    return finder_job.start(s)


def video_starts(con, s: dict) -> dict:
    starts = {}
    for key in set(s["videos"]):
        v = db.get_video(con, key)
        starts[key] = datetime.fromisoformat(v["start_at"]) if v and v["start_at"] else None
    return starts


def check_finder(con, procs: dict, sid: int) -> None:
    s, p = procs[sid]
    s["mode"] = (db.get_search(con, sid) or {}).get("mode")  # 사람이 바꿨을 수 있다
    view = finder_job.sync(con, s, video_starts(con, s))
    if p is not None:
        rc = p.poll()
        if rc is None:
            return
        if rc == 0 and view and view.get("question"):
            procs[sid] = (s, None)  # 답을 기다린다
            return
        fields = finder_job.outcome(view, rc, s["log_path"]) | {"finished_at": db.now(), "asking": None}
        db.update_search(con, sid, **fields)
        print(f"[검색 {sid}] {fields['status']} {fields.get('result') or ''}", flush=True)
        del procs[sid]
        return
    if q := finder_job.answered(con, s):
        db.mark_written(con, q["id"])
        db.update_search(con, sid, asking=None)
        print(f"[검색 {sid}] 답을 받아 이어 감", flush=True)
        procs[sid] = (s, finder_job.start(s, finder_job.reply_of(q)))


_tracks: dict[int, dict] = {}  # 검색 번호 → {트랙 id: Track}. 사진 시각 계산용, 검색마다 한 번 읽는다


def search_tracks(s: dict) -> dict:
    if s["id"] not in _tracks:
        from cctv.track import load_tracks

        found = {}
        for f in s["tracks"]:
            try:
                found |= {t.id: t for t in load_tracks(Path(f))}
            except (OSError, ValueError) as e:
                print(f"[검색 {s['id']}] 트랙을 못 읽음(시각 없이 보여 줌): {f} {e}", flush=True)
        _tracks[s["id"]] = found
    return _tracks[s["id"]]


def sync_search(con, s: dict) -> None:
    """도는 검색 하나: 웹에서 받은 답을 답 파일로 쓰고, 새 질문·판단 결과·진행을 DB에 옮긴다."""
    from cctv.ask import put_answer

    sid = s["id"]
    for q in db.unwritten_answers(con, sid):
        put_answer(Path(q["path"]), q["answer"])
        db.mark_written(con, q["id"])
    known = db.question_paths(con, sid)
    for path, q, answer in search_job.question_files(s):
        if path not in known:
            db.add_question(con, sid, path, q)
            print(f"[검색 {sid}] 질문: {q['text'].splitlines()[0]}", flush=True)
        if answer is not None and (path not in known or known[path]["answer"] is None):
            qid = db.question_paths(con, sid)[path]["id"]
            db.answer_question(con, qid, answer, by="command")  # 명령으로 답했다
    if st := search_job.read_state(s):
        starts = {}
        for key in {v for v in s["videos"]}:
            v = db.get_video(con, key)
            starts[key] = datetime.fromisoformat(v["start_at"]) if v and v["start_at"] else None
        rows = search_job.photo_rows(st, db.photo_scores(con, sid), search_tracks(s), starts)
        if rows:
            db.upsert_photos(con, sid, rows)
    db.update_search(con, sid, **search_job.progress(s))


def check_searches(con, procs: dict) -> None:
    for sid, (s, p) in list(procs.items()):
        if s.get("engine") == "finder":
            try:
                check_finder(con, procs, sid)
            except Exception as e:  # noqa: BLE001 - 이 검색만 오류로 두고 작업자는 계속 돈다
                db.update_search(con, sid, status="error", error=f"작업자 오류: {e!r}", finished_at=db.now())
                procs.pop(sid, None)
            continue
        rc = p.poll()
        sync_search(con, s)
        if rc is None:
            continue
        _tracks.pop(sid, None)
        fields = search_job.outcome(s, rc) | {"finished_at": db.now(), "asking": None}
        db.update_search(con, sid, **fields)
        print(f"[검색 {sid}] {fields['status']} {fields.get('result') or ''}", flush=True)
        del procs[sid]
    while sum(p is not None for _, p in procs.values()) < MAX_SEARCHES and (s := db.claim_search(con)):
        try:
            procs[s["id"]] = (s, launch(con, s))
        except Exception as e:  # noqa: BLE001 - 시작하지 못한 검색만 오류로 두고 작업자는 계속 돈다
            db.update_search(con, s["id"], status="error", error=f"시작 실패: {e!r}", finished_at=db.now())


def finish_prep(con, job: dict, rc: int, log_path: str) -> None:
    fields = prep_job.outcome(rc, log_path) | {"finished_at": db.now()}
    db.update_prep_job(con, job["id"], **fields)
    print(f"[전처리 {job['video_key']}] {job['stage']} {fields['status']}", flush=True)
    v = db.get_video(con, job["video_key"])
    if v and fields["status"] == "done" and is_ready(Path(v["tracks_file"]), v["camera"], Path(search_job.ZONES_DIR)):
        db.set_ready(con, v["key"], True)


def check_prep(con, running: dict) -> None:
    """running: 지금 도는 전처리 {"job", "proc", "log"} 하나, 없으면 빈 dict."""
    if running:
        rc = running["proc"].poll()
        if rc is None:
            return
        finish_prep(con, running["job"], rc, running["log"])
        running.clear()
    job = db.claim_prep_job(con)
    if job is None:
        return
    video = db.get_video(con, job["video_key"])
    if job["stage"] == "zones" and (Path(search_job.ZONES_DIR) / f"{video['camera']}.json").exists():
        # 같은 카메라의 구역이 이미 있다. prep_run도 건너뛰지만, 띄우면 키부터 찾으므로 여기서 끝낸다
        finish_prep(con, job, 0, "")
        return
    try:
        proc, log = prep_job.start(job, video)
    except Exception as e:  # noqa: BLE001
        db.update_prep_job(con, job["id"], status="error", error=f"시작 실패: {e!r}", finished_at=db.now())
        return
    db.update_prep_job(con, job["id"], log_path=log)
    print(f"[전처리 {job['video_key']}] {job['stage']} 시작 → {log}", flush=True)
    running.update(job=job, proc=proc, log=log)


def refresh_camera(con, camera: str) -> None:
    """구역이 바뀐 뒤 구역 표와 그 카메라 영상의 검색 가능 여부를 맞춘다."""
    db.set_zones(con, zones.scan_zones())
    zdir = Path(search_job.ZONES_DIR)
    for v in db.videos_of_camera(con, camera):
        db.set_ready(con, v["key"], is_ready(Path(v["tracks_file"]), camera, zdir))


def check_zones(con, running: dict) -> None:
    """running: 지금 도는 구역 작업 {"job", "proc", "log"} 하나, 없으면 빈 dict."""
    if running:
        rc = running["proc"].poll()
        if rc is None:
            return
        job = running["job"]
        if rc == 0:
            fields = {"status": "done"}
        else:
            zones.restore(job["camera"], job["backup"])
            fields = {"status": "error", "error": f"종료 코드 {rc}\n{search_job._tail(running['log'])}"}
        db.update_zone_job(con, job["id"], **fields, finished_at=db.now())
        refresh_camera(con, job["camera"])
        print(f"[구역 {job['camera']}] {fields['status']}", flush=True)
        running.clear()
    job = db.claim_zone_job(con)
    if job is None:
        return
    sources = [v["source"] for v in db.videos_of_camera(con, job["camera"])]
    try:
        if not sources:
            raise ValueError("이 카메라의 영상이 없다")
        if not job["backup"]:  # 다시 뜬 작업은 처음에 보관한 것을 그대로 쓴다
            job["backup"] = zones.backup(job["camera"])
            db.update_zone_job(con, job["id"], backup=job["backup"])
        proc, log = zones.start(job, sources)
    except Exception as e:  # noqa: BLE001
        db.update_zone_job(con, job["id"], status="error", error=f"시작 실패: {e!r}", finished_at=db.now())
        return
    db.update_zone_job(con, job["id"], log_path=log)
    print(f"[구역 {job['camera']}] 다시 만들기 시작(영상 {len(sources)}개) → {log}", flush=True)
    running.update(job=job, proc=proc, log=log)


def check_clips(con, running: dict) -> None:
    """running: 지금 자르는 영상 {"clip", "proc", "out"} 하나, 없으면 빈 dict."""
    if running:
        rc = running["proc"].poll()
        if rc is None:
            return
        c = running["clip"]
        if rc == 0:
            db.update_clip(con, c["id"], status="done", path=str(running["out"]), finished_at=db.now())
        else:
            err = running["proc"].stderr.read().decode(errors="replace")[-500:]
            db.update_clip(con, c["id"], status="error", error=f"ffmpeg 종료 코드 {rc}\n{err}", finished_at=db.now())
        print(f"[영상 자르기] 검색 {c['search_id']} 사진 {c['idx']}: {'끝남' if rc == 0 else '오류'}", flush=True)
        running.clear()
    c = db.claim_clip(con)
    if c is None:
        return
    try:
        proc, out = clips.start(c)
    except OSError as e:
        db.update_clip(con, c["id"], status="error", error=str(e), finished_at=db.now())
        return
    running.update(clip=c, proc=proc, out=out)


def main() -> None:
    con = db.connect()
    db.requeue_running_prep(con)
    db.requeue_running_zone_jobs(con)
    db.requeue_running_clips(con)
    delete_videos(con)
    delete_searches(con)
    sync(con)
    scanned = time.monotonic()
    searches = {s["id"]: (s, launch(con, s)) for s in db.running_searches(con)}
    prep: dict = {}
    zone_run: dict = {}
    clip_run: dict = {}
    lock = ShutdownLock()
    signal.signal(signal.SIGTERM, lambda sig, frame: sys.exit(128 + sig))  # finally에서 자식을 끈다
    try:
        while True:
            delete_videos(con)
            delete_searches(con)
            register_uploads(con)
            check_searches(con, searches)
            check_prep(con, prep)
            check_zones(con, zone_run)
            check_clips(con, clip_run)
            lock.hold(db.has_pending(con))
            if time.monotonic() - scanned > SCAN_EVERY_S:
                sync(con)
                scanned = time.monotonic()
            time.sleep(POLL_S)
    finally:
        procs = [p for _, p in searches.values()] + [r.get("proc") for r in (prep, zone_run, clip_run)]
        stop_children(procs)
        lock.hold(False)


def stop_children(procs: list, wait_s: float = CHILD_STOP_S) -> None:
    """작업자가 끝날 때 띄운 프로세스를 끈다. 남겨 두면 다음 작업자가 같은 검색·전처리를 또 띄워 둘이 된다.
    검색은 다음에 띄울 때 이어 가고, 전처리·구역·자르기는 시작할 때 다시 줄 세운다."""
    alive = [p for p in procs if p is not None and p.poll() is None]
    for p in alive:
        p.terminate()
    deadline = time.monotonic() + wait_s
    for p in alive:
        try:
            p.wait(max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    if alive:
        print(f"작업자 종료: 자식 프로세스 {len(alive)}개를 껐다", flush=True)
