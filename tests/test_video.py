from datetime import datetime
from pathlib import Path

import pytest

from cctv.video import start_time, video_key


def test_recorder_video_uses_smi_and_folder(tmp_path):
    folder = tmp_path / "010000"
    folder.mkdir()
    video = folder / "CH02.avi"
    video.touch()
    video.with_suffix(".smi").write_text(
        "<SAMI><SYNC Start=1000><P Class=SUBTTL>2026/11/03 01:00:01\n"
    )
    assert video_key(video) == "010000"
    assert start_time(video) == datetime(2026, 11, 3, 1, 0, 1)


def test_meva_name():
    video = Path("/x/videos/2018-03-07.17-30-06.17-35-06.school.G339.r13.avi")
    assert video_key(video) == "2018-03-07.17-30-06.17-35-06.school.G339"
    assert start_time(video) == datetime(2018, 3, 7, 17, 30, 6)


def test_meva_name_without_r13():
    video = Path("/x/2018-03-07.17-30-06.17-35-06.school.G339.avi")
    assert video_key(video) == "2018-03-07.17-30-06.17-35-06.school.G339"


def test_unknown_name_raises():
    with pytest.raises(ValueError):
        start_time(Path("/x/clip.avi"))
