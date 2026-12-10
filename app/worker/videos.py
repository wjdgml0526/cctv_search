"""cache/와 서버 폴더를 훑어 videos·sources 표에 쓸 내용을 만든다.

- scan: 트랙까지 만든 영상(cache/candidates/<영상>/tracks.json). 그 카메라의 구역 파일까지 있으면 ready.
  원본 경로는 cache/motion/<영상>.json의 source에서 읽고, 카메라·시작 시각은 원본에서 구한다.
- scan_sources: 서버 폴더(CCTV_VIDEO_ROOTS)의 영상 파일. 영상 관리의 "서버 폴더에서 고르기" 목록이 된다.
"""

import json
import os
from collections import defaultdict
from pathlib import Path

from app.db import VIDEO_EXT
from cctv.video import camera_key, start_time_or_none, video_key

ROOTS = [Path(p) for p in os.environ.get("CCTV_VIDEO_ROOTS", "/hdd/data/cctv_data:/hdd/data/meva/videos").split(":") if p]


def is_ready(tracks_file: Path, camera: str, zones_dir: Path) -> bool:
    """전처리가 끝났다 = 트랙과 그 카메라의 구역이 모두 있다."""
    return tracks_file.exists() and (zones_dir / f"{camera}.json").exists()


def scan(cache: Path = Path("cache"), zones_dir: Path = Path("cache/zones_terra")) -> tuple[list[dict], list[str]]:
    """(영상 목록, 알릴 것들)."""
    videos, warnings = [], []
    for tracks in sorted(cache.glob("candidates/*/tracks.json")):
        key = tracks.parent.name
        motion = cache / "motion" / f"{key}.json"
        if not motion.exists():
            warnings.append(f"{key}: {motion}가 없어 원본 영상을 알 수 없다")
            continue
        m = json.loads(motion.read_text())
        source = Path(m["source"])
        start = start_time_or_none(source)
        camera = camera_key(source)
        videos.append({
            "key": key,
            "camera": camera,
            "source": str(source),
            "start_at": start.isoformat() if start else None,
            "duration_s": round(m["duration_ms"] / 1000, 1) if m.get("duration_ms") else None,
            "tracks_file": str(tracks),
            "ready": int(is_ready(tracks, camera, zones_dir)),
        })
    return videos, warnings


def scan_sources(roots: list[Path] = ROOTS) -> list[dict]:
    files = sorted(
        p for r in roots if r.is_dir() for p in r.rglob("*")
        if p.suffix.lower() in VIDEO_EXT and not p.name.startswith("._") and p.is_file()  # ._는 맥 메타데이터
    )
    by_key = defaultdict(list)
    for p in files:
        by_key[video_key(p)].append(p)
    return [source_info(p, [q for q in by_key[video_key(p)] if q != p]) for p in files]


def source_info(p: Path, same: list[Path] = ()) -> dict:
    """sources 표 한 줄. same: 영상 이름이 같은 다른 파일들."""
    key, start = video_key(p), start_time_or_none(p)
    return {
        "path": str(p),
        "key": key,
        "camera": camera_key(p),
        "start_at": start.isoformat() if start else None,
        "size_bytes": p.stat().st_size,
        "conflict": f"같은 이름({key})의 파일이 또 있다: {', '.join(map(str, same))}" if same else None,
    }
