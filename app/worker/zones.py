"""카메라별 구역: 구역 폴더 훑기, 다시 만들기(보관 → prep_run zones --force → 실패하면 되돌리기).

구역 파일 4개: <카메라>.json(구역), <카메라>_frame.jpg(배경), <카메라>_grid.jpg(칸), <카메라>_overlay.jpg(구역을 칠한 그림).
build_zones는 terra에 묻기 전에 그림부터 덮어쓰므로, 중간에 실패하면 그림과 구역이 어긋난다. 그래서 먼저 보관한다.
"""

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from app.worker.search_job import MODEL, ZONES_DIR

LOG_DIR = Path("outputs/zones")
SUFFIXES = (".json", "_frame.jpg", "_grid.jpg", "_overlay.jpg")


def files_of(zones_dir: Path, camera: str) -> list[Path]:
    return [zones_dir / f"{camera}{s}" for s in SUFFIXES]


def scan_zones(zones_dir: Path | None = None) -> list[dict]:
    zones_dir = zones_dir or Path(ZONES_DIR)
    out = []
    for f in sorted(zones_dir.glob("*.json")):  # history/ 아래는 보지 않는다
        try:
            z = json.loads(f.read_text())
        except ValueError:
            continue
        overlay = zones_dir / f"{f.stem}_overlay.jpg"
        out.append({
            "camera": f.stem,
            "names": [x["name"] for x in z.get("zones", [])],
            "model": z.get("model"),
            "made_at": datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds"),
            "overlay": str(overlay) if overlay.exists() else None,
        })
    return out


def backup(camera: str, zones_dir: Path | None = None) -> str | None:
    """지금 구역 파일을 history/<카메라>-<시각>/에 복사한다. 구역이 없으면 None."""
    zones_dir = zones_dir or Path(ZONES_DIR)
    have = [f for f in files_of(zones_dir, camera) if f.exists()]
    if not have:
        return None
    dest = zones_dir / "history" / f"{camera}-{datetime.now():%Y%m%d-%H%M%S}"
    dest.mkdir(parents=True, exist_ok=True)
    for f in have:
        shutil.copy2(f, dest / f.name)
    return str(dest)


def restore(camera: str, backup_dir: str | None, zones_dir: Path | None = None) -> None:
    """보관한 파일로 되돌린다. 보관한 게 없으면(처음 만들기) 반쯤 만든 파일을 지운다."""
    zones_dir = zones_dir or Path(ZONES_DIR)
    for f in files_of(zones_dir, camera):
        saved = Path(backup_dir) / f.name if backup_dir else None
        if saved and saved.exists():
            shutil.copy2(saved, f)
        else:
            f.unlink(missing_ok=True)


def command(sources: list[str]) -> list[str]:
    return [sys.executable, "-m", "scripts.prep_run", "zones", *sources, "--force", "--out", ZONES_DIR, "--model", MODEL]


def start(job: dict, sources: list[str], log_dir: Path = LOG_DIR) -> tuple[subprocess.Popen, str]:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = str(log_dir / f"{job['camera']}-{datetime.now():%Y%m%d-%H%M%S}.log")
    with open(log_path, "a") as log:
        proc = subprocess.Popen(
            command(sources), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    return proc, log_path
