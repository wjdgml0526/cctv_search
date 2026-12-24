"""검색 하나를 따로 프로세스로 돌린다.

상태 파일(.state.json)을 만든 뒤 `scripts.search_run --resume`으로 실행한다. 지금의 `--rank` 검색과 같은 길이다.
따로 프로세스로 돌리는 이유:
- stdin을 막아 두면 cctv.ask가 터미널 대신 outputs/ask/<검색 번호>/에 질문을 쓴다(답하기: python -m scripts.answer).
  검색마다 폴더를 나눠야 어느 검색의 질문인지 안다.
- 검색 하나가 죽어도 작업자와 다른 검색은 계속 돈다. 출력은 검색마다 .log에 남는다.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODEL = os.environ.get("CCTV_MODEL", "gpt-6.1-terra")
ZONES_DIR = os.environ.get("CCTV_ZONES", "cache/zones_terra")
OUT_DIR = Path("outputs/rank")
ASK_ROOT = Path("outputs/ask")
FINISHED = ("found", "not_found", "stopped", "limit")


def prepare(search: dict, out_dir: Path = OUT_DIR) -> dict:
    """상태 파일을 만들고 searches 표에 적을 값을 돌려준다."""
    from cctv.agent import new_rank_state
    from cctv.batch import save_state
    from cctv.search import result_path

    state = new_rank_state(search["prompt"], MODEL, search["threshold"]) | {
        "tracks_files": search["tracks"], "limit": search["max_photos"], "zones_dir": ZONES_DIR,
    }
    base = str(result_path(search["prompt"], out_dir).with_suffix(""))
    save_state(Path(base + ".state.json"), state)
    return {"model": MODEL, "state_path": base + ".state.json", "log_path": base + ".log"}


def ask_dir(search: dict, root: Path | None = None) -> Path:
    return (root or ASK_ROOT) / str(search["id"])


def start(search: dict) -> subprocess.Popen:
    """상태 파일에서 시작한다. 이미 하던 검색이면 멈춘 곳에서 이어 간다."""
    log = open(search["log_path"], "a")  # noqa: SIM115 - 자식 프로세스가 쓰는 동안 열어 둔다
    try:
        return subprocess.Popen(
            [sys.executable, "-m", "scripts.search_run", "--resume", search["state_path"]],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1", "CCTV_ASK_DIR": str(ask_dir(search))},
        )
    finally:
        log.close()  # 자식이 이미 복사해 갖고 있다


def files_of(search: dict) -> list[Path]:
    """검색하면서 그 검색에만 쓰려고 만든 파일과 폴더. 원본 영상과 cache/(전처리 결과, 다른 검색도 쓰는 사진)는 넣지 않는다.
    DB에 적힌 경로가 검색 폴더 밖이면 넣지 않는다."""
    from app.worker import clips, finder_job

    sid = search["id"]
    out = [ask_dir(search), *clips.OUT_DIR.glob(f"{sid}-*.mp4")]
    d = finder_job.folder(search)
    if d.name == f"web-{sid}" and d.resolve().parent == finder_job.OUT_DIR.resolve():
        out.append(d)
    state = search.get("state_path") or ""
    if state.endswith(".state.json") and Path(state).resolve().parent == OUT_DIR.resolve():
        base = Path(state).name.removesuffix("state.json")  # 끝의 점까지. 이름이 비슷한 다른 검색을 피한다
        out += [p for p in OUT_DIR.iterdir() if p.name.startswith(base)] if OUT_DIR.is_dir() else []
    return [p for p in out if p.exists()]


def remove_files(search: dict) -> None:
    for p in files_of(search):
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink(missing_ok=True)


def _tail(path: str, n: int = 20) -> str:
    try:
        return "".join(Path(path).read_text(errors="replace").splitlines(keepends=True)[-n:])
    except OSError:
        return ""


def progress(search: dict, root: Path | None = None) -> dict:
    """상태 파일과 질문 폴더에서 searches 표에 적을 진행 값. 상태 파일을 아직 못 읽으면 질문만 본다."""
    from cctv.ask import pending

    asking = pending(ask_dir(search, root))
    out: dict = {"asking": str(asking[0]) if asking else None}
    try:
        st = json.loads(Path(search["state_path"]).read_text())
    except (OSError, ValueError, TypeError):
        return out
    dense = dense_ids(st)
    answers = st.get("answers", {})
    usage = st.get("usage", {}).values()
    tiers = [int(k[1:].split(":")[0]) for c in st.get("chunks", []) if (k := str(c.get("key", ""))).startswith("t")]
    return out | {
        "tier": tiers[-1] + 1 if tiers else None,
        "judged": sum(int(i) not in dense for i in answers),
        "hits": sum((a.get("p") or 0) >= st.get("threshold", 0.5) for a in answers.values()),
        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
        "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage),
    }


def dense_ids(state: dict) -> set[int]:
    """애매한 장면을 촘촘히 다시 본 사진 번호들."""
    return {i for sc in state.get("scenes", []) for i in sc.get("dense", [])}


def read_state(search: dict) -> dict | None:
    try:
        return json.loads(Path(search["state_path"]).read_text())
    except (OSError, ValueError, TypeError):
        return None


def question_files(search: dict, root: Path | None = None) -> list[tuple[str, dict, list[int] | None]]:
    """이 검색의 질문 파일들: (경로, 질문, 답 또는 None). 쓰다 만 파일은 다음에 읽는다."""
    out = []
    for p in sorted(ask_dir(search, root).glob("*.json")):
        if p.name.endswith(".answer.json"):
            continue
        try:
            q = json.loads(p.read_text())
            a = p.with_suffix(".answer.json")
            out.append((str(p), q, json.loads(a.read_text()) if a.exists() else None))
        except (OSError, ValueError):
            continue
    return out


def photo_rows(state: dict, known: dict[int, float | None], tracks: dict, starts: dict) -> list[dict]:
    """상태 파일의 판단 중 아직 옮기지 않은 것(또는 실패했다가 점수가 생긴 것)을 search_photos 줄로.

    tracks: 트랙 id → Track(시각 계산용), starts: 영상 이름 → 녹화 시작 시각(모르면 None).
    """
    from cctv.search import video_of
    from cctv.video import clock

    dense, items, out = dense_ids(state), state.get("items", []), []
    seq = len(known)
    for i, a in state.get("answers", {}).items():
        idx = int(i)
        if idx in known and not (known[idx] is None and a.get("p") is not None):
            continue
        tid, photo = items[idx][0], items[idx][1]
        t, start = tracks.get(tid), starts.get(video_of(tid))
        label = f"{clock(start, t.start_ms)}–{clock(start, t.end_ms)}" if t else ""
        attrs = [{"name": "대상", "answer": a["subject"]}] if a.get("subject") else []
        out.append({
            "idx": idx, "seq": seq, "track_id": tid, "photo": photo, "p": a.get("p"),
            "reason": a.get("reason") or a.get("error") or "", "answers": attrs + list(a.get("attributes") or []),
            "label": label, "dense": int(idx in dense), "video": video_of(tid),
            "start_ms": t.start_ms if t else None, "end_ms": t.end_ms if t else None,
        })
        seq += 1
    return out


def outcome(search: dict, returncode: int) -> dict:
    """끝난 프로세스의 결과를 searches 표에 적을 값으로 바꾼다."""
    try:
        status = json.loads(Path(search["state_path"]).read_text())["status"]
    except (OSError, ValueError, KeyError):
        status = None
    if returncode == 0 and status in FINISHED:
        return {"status": "done", "result": status}
    return {"status": "error", "result": status, "error": f"종료 코드 {returncode}\n{_tail(search['log_path'])}"}
