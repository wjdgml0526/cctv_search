"""자세 훑기(scan_pose): 고른 구간에서 일정 간격으로 YOLO 자세 모델을 돌려 사람 상자와 관절점을 저장한다.

저장: cache/pose/<영상>.json
    {"model", "samples": [[ms, [[conf, x1, y1, x2, y2, kx1, ky1, kc1, ... (관절 17개)], ...]], ...],
     "scanned": [[시작, 끝, 간격], ...]}
관절 순서는 COCO(코, 눈, 귀, 어깨, 팔꿈치, 손목, 엉덩이, 무릎, 발목; 왼쪽이 먼저). 좌표는 원본 화면 정수,
관절 확신도(kc)는 0~100 정수. 한 번 훑은 구간은 다음 검색에서도 다시 쓴다(같은 간격이나 더 촘촘한 간격이면).

GPU 작업은 웹 작업자 프로세스와 메모리를 나누지 않도록 따로 띄운 프로세스(python -m cctv.finder.pose)에서 한다.
코드는 우리 것이라 격리하지 않는다(LLM이 쓴 코드는 sandbox.py).
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "weights" / "yolo26l-pose.pt"
POSE_DIR = Path("cache/pose")
CONF = 0.25
BATCH = 16
IMGSZ = 960
# 시간 어림(초): 처리할 장수 / FPS + 구간 길이(초) × DECODE + 10. 넉넉하게 잡았다.
# 2026-12-22 A5000, 1080p, 0.5초 간격: MEVA 5분(600장) 23초, 1시간 영상 중 10분(1201장) 34초(모델 올리기 포함)
FPS = 40.0
DECODE = 0.02

Interval = tuple[float, float]


# --- 구간 계산 ---


def union(iv: list[Interval]) -> list[Interval]:
    out: list[list[float]] = []
    for s, e in sorted((float(a), float(b)) for a, b in iv if b > a):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def subtract(a: list[Interval], b: list[Interval]) -> list[Interval]:
    """a에서 b를 뺀 구간들."""
    out = []
    bb = union(b)
    for s, e in union(a):
        cur = s
        for bs, be in bb:
            if be <= cur or bs >= e:
                continue
            if bs > cur:
                out.append((cur, bs))
            cur = max(cur, be)
        if cur < e:
            out.append((cur, e))
    return out


def total(iv: list[Interval]) -> float:
    return sum(e - s for s, e in union(iv))


# --- 저장 ---


def pose_path(video: str, pose_dir: Path | None = None) -> Path:
    return (pose_dir or POSE_DIR) / f"{video}.json"


def load(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"model": MODEL.name, "samples": [], "scanned": []}


def scanned(data: dict, step_ms: float) -> list[Interval]:
    """이 간격 이하로 이미 훑은 구간."""
    return union([(s, e) for s, e, st in data.get("scanned", []) if st <= step_ms + 1e-6])


def merge(data: dict, samples: list, start_ms: float, end_ms: float, step_ms: float) -> dict:
    have = {round(ms, 1): dets for ms, dets in data["samples"]}
    for ms, dets in samples:
        have[round(ms, 1)] = dets
    data["samples"] = [[ms, have[ms]] for ms in sorted(have)]
    data["scanned"] = data.get("scanned", []) + [[start_ms, end_ms, step_ms]]
    return data


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    os.replace(tmp, path)


def estimate_s(todo: list[Interval], step_ms: float) -> float:
    frames = sum(math.floor((e - s) / step_ms) + 1 for s, e in todo)
    return frames / FPS + total(todo) / 1000 * DECODE + (10 if todo else 0)


# --- 훑기(따로 띄운 프로세스 안) ---


def _frames(source: Path, start_ms: float, end_ms: float, step_ms: float):
    import cv2

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise OSError(f"영상을 열 수 없다: {source}")
    try:
        if start_ms > 3000:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_ms - 3000)
        want = start_ms
        while want <= end_ms and cap.grab():
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if ms + 1.0 < want:
                continue
            ok, f = cap.retrieve()
            if ok:
                yield want, f
            while want <= ms + 1.0:
                want += step_ms
    finally:
        cap.release()


def scan(source: Path, intervals: list[Interval], step_ms: float, model_path: Path = MODEL) -> list:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    out = []

    def run(batch):
        res = model([f for _, f in batch], verbose=False, conf=CONF, imgsz=IMGSZ, device=0)
        for (ms, _), r in zip(batch, res, strict=True):
            dets = []
            if r.boxes is not None and len(r.boxes):
                boxes = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                kps = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None
                for i in range(len(boxes)):
                    row = [round(float(confs[i]), 2), *(round(float(x)) for x in boxes[i])]
                    if kps is not None:
                        for x, y, c in kps[i]:
                            row += [round(float(x)), round(float(y)), round(float(c) * 100)]
                    dets.append(row)
            out.append([round(ms, 1), dets])

    for s, e in intervals:
        batch = []
        for item in _frames(source, s, e, step_ms):
            batch.append(item)
            if len(batch) >= BATCH:
                run(batch)
                batch = []
        if batch:
            run(batch)
    return out


def run_scan(source: Path, todo: list[Interval], step_ms: float, timeout_s: float, python: str | None = None) -> tuple[list, float]:
    """따로 띄운 프로세스에서 훑고 (표본, 걸린 초)를 돌려준다. 시간을 넘으면 TimeoutError."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="pose-") as tmp:
        out = Path(tmp) / "out.json"
        cmd = [python or sys.executable, "-m", "cctv.finder.pose", "--source", str(source), "--out", str(out),
               "--step", str(step_ms), "--intervals", json.dumps(todo)]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"자세 훑기가 {timeout_s:.0f}초를 넘었다") from None
        secs = time.time() - t0
        if p.returncode != 0:
            raise RuntimeError(f"자세 훑기 실패: {p.stderr[-1500:]}")
        return json.loads(out.read_text()), secs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step", type=float, required=True)
    ap.add_argument("--intervals", required=True)
    a = ap.parse_args()
    samples = scan(a.source, [tuple(x) for x in json.loads(a.intervals)], a.step)
    a.out.write_text(json.dumps(samples, separators=(",", ":")))


if __name__ == "__main__":
    main()
