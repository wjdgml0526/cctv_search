"""영상 전체를 낮은 fps로 YOLO 검출만 해서(추적 없음) 물체가 있던 시점과 자리를 남긴다.

배경 차분과 따로 돌려, 차분이 놓친 물체와 제자리에 있는 물체(차 옆에서 짐 싣는 사람)도
후보가 되게 한다(병렬 2단계). 주차된 차처럼 계속 같은 자리에 있는 검출에는 "정지"를
표시한다. 거르지 않고 후보 순서를 뒤로 미는 데만 쓴다.
"""

import json
from bisect import bisect_left
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class SweepParams:
    model: str = "weights/yolo26l.pt"
    imgsz: int = 1280
    # 추적 없이 검출만 하므로, 추적기가 새 트랙을 시작하는 기준(new_track_thresh)과 같게 둔다
    conf: float = 0.25
    sample_ms: float = 500.0  # 2fps
    # 정지 판정: 앞뒤 static_window_s 안에서 static_step_s 간격 표본을 보고,
    # 그 static_frac 이상에서 같은 클래스 박스가 IoU static_iou 이상으로 겹치면 정지
    static_window_s: float = 30.0
    static_step_s: float = 5.0
    static_frac: float = 0.8
    static_iou: float = 0.7
    static_min_neighbors: int = 3  # 영상 처음·끝이라 표본이 이보다 적으면 정지로 보지 않는다


# 검출 하나: [클래스 이름, 신뢰도, x1, y1, x2, y2, 정지 여부]
Det = list


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a(N×4), b(M×4) xyxy 박스의 IoU(N×M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def mark_static(samples: list[tuple[float, list[Det]]], p: SweepParams) -> None:
    """samples [(ms, [검출...])]의 검출마다 정지 여부(마지막 값)를 채운다."""
    times = [ms for ms, _ in samples]
    arrays = []
    for _, dets in samples:
        boxes = np.array([d[2:6] for d in dets], np.float32).reshape(-1, 4)
        arrays.append((boxes, [d[0] for d in dets]))
    k = int(p.static_window_s // p.static_step_s)
    step = p.static_step_s * 1000
    for i, (ms, dets) in enumerate(samples):
        if not dets:
            continue
        boxes, classes = arrays[i]
        neighbors = []
        for j in range(-k, k + 1):
            if j == 0:
                continue
            t = ms + j * step
            if t < times[0] - 1 or t > times[-1] + 1:
                continue
            n = bisect_left(times, t)
            n = min(range(max(0, n - 1), min(len(times), n + 1)), key=lambda x: abs(times[x] - t))
            neighbors.append(n)
        hits = np.zeros(len(dets), np.int32)
        for n in neighbors:
            nb, nc = arrays[n]
            if len(nb) == 0:
                continue
            m = iou_matrix(boxes, nb) >= p.static_iou
            same = np.array([[a == b for b in nc] for a in classes], bool)
            hits += (m & same).any(axis=1)
        enough = len(neighbors) >= p.static_min_neighbors
        for d, h in zip(dets, hits):
            d[6] = bool(enough and h >= p.static_frac * len(neighbors))


def sweep_video(video: Path, params: SweepParams | None = None) -> list[tuple[float, list[Det]]]:
    from ultralytics import YOLO  # 무거워서 쓸 때만 불러온다

    p = params or SweepParams()
    model = YOLO(p.model)
    names = model.names
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"영상을 열 수 없다: {video}")
    samples: list[tuple[float, list[Det]]] = []
    next_ms = 0.0
    while cap.grab():
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if ms < next_ms - 1.0:  # 헤더 fps가 틀린 영상이 있어 POS_MSEC로 간격을 맞춘다
            continue
        while next_ms <= ms + 1.0:
            next_ms += p.sample_ms
        ok, frame = cap.retrieve()
        if not ok:
            continue
        r = model.predict(frame, imgsz=p.imgsz, conf=p.conf, verbose=False)[0]
        dets: list[Det] = []
        if r.boxes is not None:
            for b, c, cf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
                dets.append([names[c], round(cf, 3), *(int(v) for v in b), False])
        samples.append((round(ms, 1), dets))
    cap.release()
    mark_static(samples, p)
    return samples


def save_sweep(path: Path, samples, params: SweepParams, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"source": source, "params": asdict(params), "samples": samples}
    path.write_text(json.dumps(data))


def load_sweep(path: Path) -> list[tuple[float, list[Det]]]:
    return [(ms, dets) for ms, dets in json.loads(path.read_text())["samples"]]
