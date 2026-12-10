"""전처리 단계 하나를 따로 프로세스로 돌린다: `scripts.prep_run <단계> <영상>`.

prep_run은 이미 만든 캐시가 있으면 건너뛰므로, 같은 단계를 다시 돌려도 된다.
구역(zones)은 카메라마다 하나라, 그 카메라의 구역이 이미 있으면 terra를 부르지 않고 끝난다.
"""

import os
import subprocess
import sys
from pathlib import Path

from app.worker.search_job import MODEL, ZONES_DIR, _tail

LOG_DIR = Path("outputs/prep")


def command(job: dict, video: dict) -> list[str]:
    cmd = [sys.executable, "-m", "scripts.prep_run", job["stage"], video["source"]]
    if job["stage"] == "zones":
        cmd += ["--out", ZONES_DIR, "--model", MODEL]
    return cmd


def start(job: dict, video: dict, log_dir: Path = LOG_DIR) -> tuple[subprocess.Popen, str]:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = str(log_dir / f"{video['key']}.{job['stage']}.log")
    with open(log_path, "a") as log:  # 자식이 복사해 갖고 있으므로 바로 닫아도 된다
        proc = subprocess.Popen(
            command(job, video), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    return proc, log_path


def outcome(returncode: int, log_path: str) -> dict:
    if returncode == 0:
        return {"status": "done"}
    return {"status": "error", "error": f"종료 코드 {returncode}\n{_tail(log_path)}"}
