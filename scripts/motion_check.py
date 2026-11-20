"""영상 하나에 배경 차분을 돌려 눈으로 확인할 결과를 저장한다.

실행(프로젝트 폴더에서):
    uv run python -m scripts.motion_check /hdd/data/cctv_data/000000/CH02.avi outputs/motion --vt 16 8

폴더 이름(HHMMSS)과 smi 날짜로 실제 시각을 계산한다. 계산 시각은 녹화기 시각과
몇 초 차이 날 수 있다(cctv_search 위키 "화면 표시").
"""

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cctv.motion import MotionParams, MotionResult, detect_motion

RECORD_DATE = datetime(2026, 11, 3)  # smi에 적힌 녹화 날짜
TILE = (480, 270)
MAX_SEGMENTS_IN_SHEET = 40
N_MISSED = 30


def real_time(start: datetime, ms: float) -> str:
    return (start + timedelta(milliseconds=ms)).strftime("%H:%M:%S")


def read_frames_at(video: Path, times_ms: list[float]) -> dict[float, np.ndarray]:
    """처음부터 순서대로 읽으며, 각 목표 시각 이후 첫 프레임을 가져온다."""
    targets = sorted(set(times_ms))
    out: dict[float, np.ndarray] = {}
    cap = cv2.VideoCapture(str(video))
    i = 0
    while i < len(targets) and cap.grab():
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if ms + 1.0 < targets[i]:
            continue
        ok, frame = cap.retrieve()
        while i < len(targets) and targets[i] <= ms + 1.0:
            if ok:
                out[targets[i]] = frame
            i += 1
    cap.release()
    return out


def nearest_boxes(result: MotionResult, ms: float, tol_ms: float = 1000):
    if not result.boxes:
        return []
    key = min(result.boxes, key=lambda k: abs(k - ms))
    return result.boxes[key] if abs(key - ms) <= tol_ms else []


def tile(frame: np.ndarray, label: str, boxes=(), scale=(1.0, 1.0)) -> np.ndarray:
    img = frame.copy()
    for x, y, w, h in boxes:
        sx, sy = scale
        p1 = (int(x * sx), int(y * sy))
        p2 = (int((x + w) * sx), int((y + h) * sy))
        cv2.rectangle(img, p1, p2, (0, 0, 255), 3)
    img = cv2.resize(img, TILE, interpolation=cv2.INTER_AREA)
    cv2.putText(img, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img


def grid(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    blank = np.zeros_like(tiles[0])
    tiles = tiles + [blank] * (-len(tiles) % cols)
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def save_outputs(video, result, params, start, out_dir, prefix):
    segs = result.segments

    # 1) 구간 CSV
    with open(out_dir / f"{prefix}_segments.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["idx", "start_ms", "end_ms", "start", "end", "length_s", "max_fg_ratio"]
        )
        for i, (s, e) in enumerate(segs):
            r = result.fg_ratio_per_s[int(s // 1000) : int(e // 1000) + 1]
            w.writerow(
                [
                    i,
                    round(s),
                    round(e),
                    real_time(start, s),
                    real_time(start, e),
                    round((e - s) / 1000, 1),
                    round(float(r.max()) if len(r) else 0.0, 4),
                ]
            )

    # 2) 히트맵: 전경 횟수를 log로 눌러 배경 위에 겹친다
    hm = np.log1p(result.heatmap.astype(np.float32))
    hm = (255 * hm / hm.max()).astype(np.uint8) if hm.max() > 0 else hm.astype(np.uint8)
    color = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    bgimg = cv2.cvtColor(
        cv2.cvtColor(result.background, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
    )
    bgimg = cv2.convertScaleAbs(bgimg, alpha=3.0)  # 어두워서 밝게
    overlay = np.where(
        hm[..., None] > 0, cv2.addWeighted(bgimg, 0.4, color, 0.6, 0), bgimg
    )
    cv2.imwrite(str(out_dir / f"{prefix}_heatmap.jpg"), overlay)

    # 3) 타임라인 그래프
    fig, ax = plt.subplots(figsize=(16, 3.5))
    minutes = np.arange(len(result.fg_ratio_per_s)) / 60
    ax.plot(minutes, result.fg_ratio_per_s * 100, lw=0.6)
    for s, e in segs:
        ax.axvspan(s / 60000, e / 60000, color="orange", alpha=0.3)
    ax.set_xlabel("minutes from file start")
    ax.set_ylabel("foreground % (max per second)")
    ax.set_title(f"{prefix}: {len(segs)} segments (orange)")
    ax.set_xlim(0, minutes[-1] if len(minutes) else 60)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_timeline.png", dpi=100)
    plt.close(fig)

    # 4) 구간 처음·가운데·끝, 5) 구간 밖 무작위 시점
    shown = segs[:MAX_SEGMENTS_IN_SHEET]
    seg_times = [t for s, e in shown for t in (s, (s + e) / 2, e)]
    rng = np.random.default_rng(0)
    missed_times: list[float] = []
    for _ in range(10000):
        if len(missed_times) >= N_MISSED:
            break
        t = float(rng.uniform(params.warmup_s * 1000, result.duration_ms))
        if not any(s <= t <= e for s, e in segs):
            missed_times.append(t)
    missed_times.sort()
    frames = read_frames_at(video, seg_times + missed_times)

    h0, w0 = next(iter(frames.values())).shape[:2] if frames else (1080, 1920)
    scale = (w0 / params.size[0], h0 / params.size[1])
    if shown:
        tiles = []
        for i, (s, e) in enumerate(shown):
            for name, t in (("start", s), ("mid", (s + e) / 2), ("end", e)):
                if t in frames:
                    label = f"#{i} {name} {real_time(start, t)}"
                    tiles.append(
                        tile(frames[t], label, nearest_boxes(result, t), scale)
                    )
        if tiles:
            cv2.imwrite(
                str(out_dir / f"{prefix}_segments.jpg"),
                grid(tiles, 3),
                [cv2.IMWRITE_JPEG_QUALITY, 85],
            )
    if missed_times:
        tiles = [
            tile(frames[t], real_time(start, t)) for t in missed_times if t in frames
        ]
        cv2.imwrite(
            str(out_dir / f"{prefix}_missed.jpg"),
            grid(tiles, 5),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument(
        "--vt", type=float, nargs="+", default=[16.0], help="varThreshold 값들"
    )
    args = ap.parse_args()

    folder = args.video.parent.name  # HHMMSS
    start = RECORD_DATE + timedelta(
        hours=int(folder[:2]), minutes=int(folder[2:4]), seconds=int(folder[4:6])
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for vt in args.vt:
        params = MotionParams(var_threshold=vt)
        result = detect_motion(args.video, params)
        prefix = f"{folder}_vt{vt:g}"
        save_outputs(args.video, result, params, start, args.out_dir, prefix)
        total = sum(e - s for s, e in result.segments) / 1000
        print(
            f"{prefix}: {len(result.segments)} segments, total {total:.0f}s", flush=True
        )


if __name__ == "__main__":
    main()
