"""검색 하나를 따로 프로세스로 돌린다.

상태 파일(.state.json)을 만든 뒤 `scripts.search_run --resume`으로 실행한다. 지금의 `--rank` 검색과 같은 길이다.
따로 프로세스로 돌리는 이유:
- stdin을 막아 두면 cctv.ask가 터미널 대신 outputs/ask/<검색 번호>/에 질문을 쓴다(답하기: python -m scripts.answer).
  검색마다 폴더를 나눠야 어느 검색의 질문인지 안다.
- 검색 하나가 죽어도 작업자와 다른 검색은 계속 돈다. 출력은 검색마다 .log에 남는다.
"""

import json
import os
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
    dense = {i for sc in st.get("scenes", []) for i in sc.get("dense", [])}
    answers = st.get("answers", {})
    usage = st.get("usage", {}).values()
    return out | {
        "judged": sum(int(i) not in dense for i in answers),
        "hits": sum((a.get("p") or 0) >= st.get("threshold", 0.5) for a in answers.values()),
        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
        "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage),
    }


def outcome(search: dict, returncode: int) -> dict:
    """끝난 프로세스의 결과를 searches 표에 적을 값으로 바꾼다."""
    try:
        status = json.loads(Path(search["state_path"]).read_text())["status"]
    except (OSError, ValueError, KeyError):
        status = None
    if returncode == 0 and status in FINISHED:
        return {"status": "done", "result": status}
    return {"status": "error", "result": status, "error": f"종료 코드 {returncode}\n{_tail(search['log_path'])}"}
