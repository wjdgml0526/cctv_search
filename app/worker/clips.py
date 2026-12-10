"""결과 화면의 "영상 보기": 원본에서 장면 앞뒤를 잘라 브라우저가 재생하는 mp4로 만든다.

누를 때만 자른다(20초 한 개에 약 2초, 1080p H.264 녹화기 영상 기준 2026-12-10). 미리 다 자르면 보지 않을 후보까지 자른다.
가로 1280으로 줄이고(더 작은 영상은 그대로) 다시 인코딩한다. -c copy는 키프레임에 맞춰 잘려 시작이 몇 초 어긋난다.
"""

import subprocess
from pathlib import Path

OUT_DIR = Path("outputs/clips")


def out_path(clip: dict, out_dir: Path | None = None) -> Path:
    return (out_dir or OUT_DIR) / f"{clip['search_id']}-{clip['idx']}.mp4"


def command(clip: dict, out: Path) -> list[str]:
    return [
        "ffmpeg", "-loglevel", "error", "-y", "-ss", f"{clip['start_s']:.2f}", "-i", clip["source"],
        "-t", f"{clip['length_s']:.2f}", "-vf", "scale=min(1280\\,iw):-2", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "26", "-an", "-movflags", "+faststart", str(out),
    ]


def start(clip: dict, out_dir: Path | None = None) -> tuple[subprocess.Popen, Path]:
    """원본이 없으면 FileNotFoundError."""
    if not Path(clip["source"]).is_file():
        raise FileNotFoundError("원본 영상이 없습니다(지웠거나 옮겼습니다)")
    out = out_path(clip, out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(command(clip, out), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return proc, out
