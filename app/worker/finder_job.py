"""새 검색(cctv.finder) 하나를 따로 프로세스로 돌리고, 그 상태를 DB에 옮긴다.

- 프로세스는 사람에게 물을 것이 생기면 view.json에 질문을 적고 끝난다. 작업자는 질문을 questions 표에 옮기고,
  웹에서 답이 오면 그 답(--reply)으로 다시 띄운다. 그동안 프로세스는 없다(LangGraph 체크포인트가 상태를 지닌다).
- 검색 중에 사람이 바꾼 방식(searches.mode)과 "이 장면이 맞다"(search_photos.confirmed)는 inbox.json으로 넘긴다.
- 판단한 장면은 search_photos에 옮긴다(track_id 칸 = 장면 번호, p = 예 1 / 모름 0.5 / 아니오 0).
- 금액은 DB에 옮기지 않는다(비용 장부 data/cost.sqlite에만 있다).
- 판단 모델은 CCTV_JUDGE(qwen / terra, 기본 qwen)로 정해 job.json에 적는다. 검색마다 처음 정한 것을 계속 쓴다.
"""

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from app import db

OUT_DIR = Path("outputs/finder")
MODEL = os.environ.get("CCTV_MODEL", "gpt-6.1-terra")
ZONES_DIR = os.environ.get("CCTV_ZONES", "cache/zones_terra")
JUDGE = os.environ.get("CCTV_JUDGE", "qwen")
NO_SAMPLE_MARK = "[no 표본] "
LIMIT_KRW = 1000
SCORE = {"yes": 1.0, "unsure": 0.5, "no": 0.0}
WORD = {"yes": "예", "unsure": "모름", "no": "아니오"}
RESULT = {"candidates": "found", "not_found": "not_found", "stopped": "stopped", "steps": "limit", "answered": "answered"}


def folder(s: dict, out_dir: Path | None = None) -> Path:
    return Path(s["finder_dir"]) if s.get("finder_dir") else (out_dir or OUT_DIR) / f"web-{s['id']}"


def prepare(s: dict, out_dir: Path | None = None) -> dict:
    d = folder(s, out_dir)
    d.mkdir(parents=True, exist_ok=True)
    job = {"search_id": s["id"], "prompt": s["prompt"], "videos": s["videos"], "limit_krw": LIMIT_KRW,
           "mode": s.get("mode") or "", "zones_dir": ZONES_DIR, "judge": JUDGE}
    (d / "job.json").write_text(json.dumps(job, ensure_ascii=False, indent=1))
    return {"model": MODEL, "finder_dir": str(d), "log_path": str(d / "run.log")}


def read_view(s: dict) -> dict | None:
    try:
        return json.loads((folder(s) / "view.json").read_text())
    except (OSError, ValueError):
        return None


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    os.replace(tmp, path)


def start(s: dict, reply: dict | None = None, python: str | None = None) -> subprocess.Popen:
    """띄운다. 답으로 이어 가면 view.json의 질문을 먼저 지운다(옛 질문을 새 질문으로 다시 옮기지 않게)."""
    d = folder(s)
    if reply is not None and (v := read_view(s)):
        _write_json(d / "view.json", v | {"question": None, "status": "running"})
    cmd = [python or sys.executable, "-m", "cctv.finder.run", "--dir", str(d)]
    if reply is not None:
        cmd += ["--reply", json.dumps(reply, ensure_ascii=False)]
    log = open(d / "run.log", "a")  # noqa: SIM115 - 자식 프로세스가 쓰는 동안 열어 둔다
    try:
        return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"})
    finally:
        log.close()


def write_inbox(con, s: dict) -> None:
    box = {"mode": s.get("mode") or "", "confirmed": db.confirmed_scenes(con, s["id"])}
    path = folder(s) / "inbox.json"
    try:
        if json.loads(path.read_text()) == box:
            return
    except (OSError, ValueError):
        pass
    _write_json(path, box)


def _clock(start: datetime | None, ms: float) -> str:
    from cctv.video import clock

    return clock(start, ms)


def photo_rows(view: dict, index: dict[str, int], starts: dict[str, datetime | None]) -> list[dict]:
    """판단한 장면 → search_photos 줄. index: 이미 옮긴 장면 번호 → 사진 번호."""
    notes = view.get("shown", {})
    shown = set(notes) | set(view.get("confirmed", [])) | set((view.get("result") or {}).get("scene_ids", []))
    rows, nxt = [], max(index.values(), default=-1) + 1
    for v in view.get("verdicts", []):
        sid = v["scene_id"]
        if sid in index:
            idx = index[sid]
        else:
            idx, nxt = nxt, nxt + 1
        start = starts.get(v["video"])
        ps = v.get("photos") or [""]
        reason = v.get("reason", "")
        if str(notes.get(sid, "")).startswith("no 표본"):  # 판단 모델이 no라 한 것을 사람이 직접 보게 보여 준 장면
            reason = NO_SAMPLE_MARK + reason
        rows.append({
            # 판단 사진은 순간마다 낱장이라 가운데 순간을 대표로 보인다(전체 동작은 장면 재생으로 본다)
            "idx": idx, "seq": idx, "track_id": sid, "photo": ps[len(ps) // 2],
            "p": SCORE.get(v.get("answer")), "reason": reason,
            "answers": [{"name": "판단", "answer": WORD.get(v.get("answer"), v.get("answer"))}],
            "label": f"{_clock(start, v['start_ms'])}–{_clock(start, v['end_ms'])}", "dense": 0,
            "video": v["video"], "start_ms": v["start_ms"], "end_ms": v["end_ms"], "shown": int(sid in shown),
        })
    return rows


def question_key(s: dict, q: dict, n: int) -> str:
    h = hashlib.sha1(json.dumps(q, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:8]
    return f"finder:{s['id']}:{n}:{h}"


def reply_of(q: dict) -> dict:
    """웹에서 받은 답(questions 줄) → run --reply."""
    kind, pick = (q["data"] or {}).get("kind"), (q["answer"] or [None])[0]
    if kind == "finder_budget":
        return {"more": pick == 0}
    if kind == "finder_gpu":
        return {"ok": pick == 0}
    if (q["data"] or {}).get("free_text"):
        return {"answer": q.get("answer_text") or ""}
    return {"answer": q["options"][pick] if pick is not None else ""}


def sync(con, s: dict, starts: dict[str, datetime | None]) -> dict | None:
    """inbox를 쓰고 view.json을 DB에 옮긴다. 새 질문이 있으면 questions에 넣는다. 읽은 view를 돌려준다."""
    sid = s["id"]
    write_inbox(con, s)
    view = read_view(s)
    if view is None:
        return None
    rows = photo_rows(view, db.scene_index(con, sid), starts)
    if rows:
        db.upsert_photos(con, sid, rows)
    fields: dict = {"judged": len(view.get("verdicts", [])),
                    "hits": sum(v.get("answer") == "yes" for v in view.get("verdicts", []))}
    if view.get("mode") and not s.get("mode"):
        fields["mode"] = view["mode"]
        s["mode"] = view["mode"]
    q = view.get("question")
    if q and db.open_question(con, sid) is None:
        n = sum(1 for p in db.question_paths(con, sid) if p.startswith("finder:"))
        key = question_key(s, q, n)
        if db.add_finder_question(con, sid, key, q):
            print(f"[검색 {sid}] 질문: {q.get('message', '')}", flush=True)
    fields["asking"] = "finder" if q else None
    if view.get("coverage"):
        fields["coverage"] = json.dumps(view["coverage"], ensure_ascii=False)
    db.update_search(con, sid, **fields)
    return view


def answered(con, s: dict) -> dict | None:
    """웹에서 답했지만 아직 프로세스에 넘기지 않은 질문."""
    got = [q for q in db.unwritten_answers(con, s["id"]) if str(q["path"]).startswith("finder:")]
    return got[-1] if got else None


def outcome(view: dict | None, rc: int, log_path: str) -> dict:
    """끝난 프로세스(질문 없이)를 searches 표에 적을 값으로."""
    if rc != 0 or view is None or view.get("status") in (None, "running", "waiting"):
        tail = ""
        try:
            tail = "".join(Path(log_path).read_text(errors="replace").splitlines(keepends=True)[-20:])
        except OSError:
            pass
        return {"status": "error", "error": f"종료 코드 {rc}\n{tail}"}
    r = view.get("result") or {}
    out = {"status": "done", "result": RESULT.get(r.get("status") or view.get("status"), r.get("status")),
           "summary": r.get("summary") or ""}
    if r.get("coverage"):
        out["coverage"] = json.dumps(r["coverage"], ensure_ascii=False)
    return out
