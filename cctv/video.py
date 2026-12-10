"""영상 파일의 녹화 시작 시각을 구한다.

같은 폴더의 smi 자막 첫 줄에 녹화기 시각이 적혀 있다(예: 2026/11/03 00:00:00).
smi가 없으면 MEVA 형식 파일 이름(2018-03-07.17-30-06....)에서 읽는다.
실제 시각 = 시작 시각 + CAP_PROP_POS_MSEC. 녹화기 시각과는 몇 초 차이 날 수 있다.
시작 시각을 모르는 영상(올린 mp4 등)은 영상 안 경과 시간을 "+00:12:34"처럼 적는다(clock).
"""

import re
from datetime import datetime, timedelta
from pathlib import Path

_SMI_TIME = re.compile(r"(\d{4})/(\d{2})/(\d{2}) (\d{2}):(\d{2}):(\d{2})")
_MEVA_NAME = re.compile(r"^(\d{4})-(\d{2})-(\d{2})\.(\d{2})-(\d{2})-(\d{2})\.")


def video_key(video: Path) -> str:
    """결과 파일과 트랙 id에 쓸 영상 이름. 녹화기 영상은 폴더 이름(000000), 그 밖은 파일 이름."""
    if video.with_suffix(".smi").exists():
        return video.parent.name
    return video.name.split(".r13")[0].removesuffix(video.suffix)


def camera_key(video: Path) -> str:
    """구역 파일에 쓸 카메라 이름. 녹화기 영상은 파일 이름(CH02), MEVA는 카메라 이름(G336).

    같은 카메라의 클립들이 구역 하나를 함께 쓴다. 다른 현장에서도 CH02가 오면 겹친다(그때 바꾼다).
    """
    if video.with_suffix(".smi").exists():
        return video.stem
    for part in video.name.split("."):
        if re.fullmatch(r"G\d+", part):
            return part
    return video_key(video)


def start_time(video: Path) -> datetime:
    smi = video.with_suffix(".smi")
    if smi.exists():
        text = smi.read_text(encoding="utf-8", errors="replace")
        m = _SMI_TIME.search(text)
        if not m:
            raise ValueError(f"smi에서 시각을 찾지 못했다: {smi}")
        return datetime(*map(int, m.groups()))
    m = _MEVA_NAME.match(video.name)  # 예: 2018-03-07.17-30-06.17-35-06.school.G339.r13.avi
    if m:
        return datetime(*map(int, m.groups()))
    raise ValueError(f"시작 시각을 알 수 없다(smi도, MEVA 형식 이름도 아님): {video}")


def real_time(start: datetime, ms: float) -> datetime:
    return start + timedelta(milliseconds=ms)


def start_time_or_none(video: Path) -> datetime | None:
    """시작 시각. 알 수 없으면 None(그때는 clock이 경과 시간을 적는다)."""
    try:
        return start_time(video)
    except ValueError:
        return None


def clock(start: datetime | None, ms: float, tenths: bool = False) -> str:
    """사진·결과에 적을 시각. 시작 시각을 알면 실제 시각(00:12:34), 모르면 경과 시간(+00:12:34)."""
    if start is not None:
        t = real_time(start, ms)
        return t.strftime("%H:%M:%S.%f")[:-5] if tenths else t.strftime("%H:%M:%S")
    d = int(ms // 100) if tenths else int(ms // 1000)
    sec, frac = (d // 10, d % 10) if tenths else (d, None)
    text = f"+{sec // 3600:02d}:{sec // 60 % 60:02d}:{sec % 60:02d}"
    return f"{text}.{frac}" if tenths else text
