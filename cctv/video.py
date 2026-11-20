"""영상 파일의 녹화 시작 시각을 구한다.

같은 폴더의 smi 자막 첫 줄에 녹화기 시각이 적혀 있다(예: 2026/11/03 00:00:00).
실제 시각 = 시작 시각 + CAP_PROP_POS_MSEC. 녹화기 시각과는 몇 초 차이 날 수 있다.
"""

import re
from datetime import datetime, timedelta
from pathlib import Path

_SMI_TIME = re.compile(r"(\d{4})/(\d{2})/(\d{2}) (\d{2}):(\d{2}):(\d{2})")


def start_time(video: Path) -> datetime:
    smi = video.with_suffix(".smi")
    text = smi.read_text(encoding="utf-8", errors="replace")
    m = _SMI_TIME.search(text)
    if not m:
        raise ValueError(f"smi에서 시각을 찾지 못했다: {smi}")
    return datetime(*map(int, m.groups()))


def real_time(start: datetime, ms: float) -> datetime:
    return start + timedelta(milliseconds=ms)
