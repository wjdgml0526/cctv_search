"""영상 파일마다 첫 프레임, 30분 지점, 마지막 프레임을 저장한다.

화면 속 시각 표시 위치를 찾고, 화면 시각과 계산 시각(smi 날짜 + 폴더 시각 + POS_MSEC)을
비교하기 위한 확인용 스크립트다. 헤더 fps가 틀려서 건너뛰기(POS_FRAMES/POS_MSEC set)를
쓰지 않고 처음부터 순서대로 읽는다.

실행: uv run scripts/grab_frames.py /hdd/data/cctv_data outputs/frames
"""

import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

RECORD_DATE = datetime(2026, 11, 3)  # smi에 적힌 녹화 날짜
MID_MS = 30 * 60 * 1000


def gray_score(frame: np.ndarray) -> float:
    """채널 간 차이의 평균. 0에 가까우면 흑백(적외선) 화면이다."""
    b, g, r = (frame[:, :, i].astype(np.int16) for i in range(3))
    return float((np.abs(b - g) + np.abs(g - r)).mean())


def grab(video: Path, out_dir: Path, folder: str) -> list[dict]:
    start = RECORD_DATE + timedelta(
        hours=int(folder[:2]), minutes=int(folder[2:4]), seconds=int(folder[4:6])
    )
    cap = cv2.VideoCapture(str(video))
    rows = []

    def save(tag: str, frame: np.ndarray, idx: int, ms: float) -> None:
        path = out_dir / f"{folder}_{tag}.jpg"
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        calc = start + timedelta(milliseconds=ms)
        rows.append(
            {
                "folder": folder,
                "tag": tag,
                "frame_idx": idx,
                "pos_msec": round(ms, 1),
                "calc_time": calc.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "gray_score": round(gray_score(frame), 2),
            }
        )

    idx = -1
    mid_done = False
    last = None  # (frame_idx, pos_msec)
    while cap.grab():
        idx += 1
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if idx == 0 or (not mid_done and ms >= MID_MS):
            ok, frame = cap.retrieve()
            if ok:
                if idx == 0:
                    save("first", frame, idx, ms)
                else:
                    save("mid", frame, idx, ms)
                    mid_done = True
        last = (idx, ms)
    cap.release()

    # 마지막 프레임: 끝까지 센 뒤 다시 열어 그 프레임까지 읽는다(매 프레임 retrieve는 느리다)
    if last is not None:
        cap = cv2.VideoCapture(str(video))
        for _ in range(last[0]):
            cap.grab()
        ok, frame = cap.read()
        if ok:
            save("last", frame, last[0], cap.get(cv2.CAP_PROP_POS_MSEC))
        cap.release()
    print(f"{folder}: {idx + 1} frames", flush=True)
    return rows


def main() -> None:
    data_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        # ._CH02.avi(맥 메타데이터 파일)는 고르지 않는다
        video = folder_dir / "CH02.avi"
        if video.exists():
            rows += grab(video, out_dir, folder_dir.name)
    with open(out_dir / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
