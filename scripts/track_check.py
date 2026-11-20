"""영상 하나에 YOLO + 추적을 돌려 눈으로 확인할 결과를 저장한다.

실행(프로젝트 폴더에서):
    uv run python -m scripts.track_check /hdd/data/cctv_data/000000/CH02.avi

움직임 구간은 cache/motion/<폴더>.json에서 읽는다. 없으면 배경 차분 확인 결과
(outputs/motion/<폴더>_vt16_segments.csv)에서 옮겨 만든다.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from cctv.track import TrackParams, save_tracks, track_video
from cctv.video import real_time, start_time

THUMB_W = 480


def load_segments(folder: str) -> list[tuple[float, float]]:
    cache = Path("cache/motion") / f"{folder}.json"
    if not cache.exists():
        src = Path("outputs/motion") / f"{folder}_vt16_segments.csv"
        with open(src) as f:
            rows = list(csv.DictReader(f))
        segs = [(float(r["start_ms"]), float(r["end_ms"])) for r in rows]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"source": str(src), "segments": segs}))
    return [tuple(s) for s in json.loads(cache.read_text())["segments"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/tracks"))
    args = ap.parse_args()

    folder = args.video.parent.name
    start = start_time(args.video)
    segs = load_segments(folder)
    params = TrackParams()
    tracks = track_video(
        args.video,
        segs,
        Path("cache/grids") / folder,
        params,
        label_time=lambda ms: real_time(start, ms).strftime("%H:%M:%S"),
    )
    save_tracks(Path("cache/tracks") / f"{folder}.json", tracks, params)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"{folder}_tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "cls",
                "conf",
                "start",
                "end",
                "length_s",
                "n_frames",
                "moved",
                "direction",
            ]
        )
        for t in tracks:
            w.writerow(
                [
                    t.id,
                    t.cls,
                    t.conf,
                    real_time(start, t.start_ms).strftime("%H:%M:%S"),
                    real_time(start, t.end_ms).strftime("%H:%M:%S"),
                    round((t.end_ms - t.start_ms) / 1000, 1),
                    t.n_frames,
                    t.moved,
                    t.direction,
                ]
            )

    # 움직인 트랙의 격자 이미지를 줄여 한 장으로 모은다
    thumbs = []
    for t in tracks:
        if not t.grid:
            continue
        g = cv2.imread(t.grid)
        g = cv2.resize(g, (THUMB_W, int(g.shape[0] * THUMB_W / g.shape[1])))
        bar = np.zeros((28, THUMB_W, 3), np.uint8)
        cv2.putText(
            bar, f"{t.id} {t.cls} {t.direction}", (6, 20), 0, 0.55, (255, 255, 255), 1
        )
        thumbs.append(np.vstack([bar, g]))
    if thumbs:
        h = max(x.shape[0] for x in thumbs)
        thumbs = [
            np.vstack([x, np.zeros((h - x.shape[0], THUMB_W, 3), np.uint8)])
            for x in thumbs
        ]
        thumbs += [np.zeros_like(thumbs[0])] * (-len(thumbs) % 4)
        sheet = np.vstack(
            [np.hstack(thumbs[i : i + 4]) for i in range(0, len(thumbs), 4)]
        )
        cv2.imwrite(
            str(args.out / f"{folder}_grids.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85]
        )

    moved = [t for t in tracks if t.moved]
    by_cls: dict[str, list[int]] = {}
    for t in tracks:
        by_cls.setdefault(t.cls, [0, 0])[0 if t.moved else 1] += 1
    print(f"{folder}: 구간 {len(segs)}개, 트랙 {len(tracks)}개(움직임 {len(moved)}개)")
    for c, (m, s) in sorted(by_cls.items()):
        print(f"  {c}: 움직임 {m}, 정지 {s}")


if __name__ == "__main__":
    main()
