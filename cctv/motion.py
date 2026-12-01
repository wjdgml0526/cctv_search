"""배경 차분(MOG2)으로 영상에서 움직임이 있는 구간을 찾는다.

헤더 fps가 틀린 영상이 있어서(cctv_search 위키 참고) 프레임 번호가 아니라
CAP_PROP_POS_MSEC로 시각을 구하고, 처음부터 순서대로 읽는다.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class MotionParams:
    sample_ms: float = 200.0  # 이 간격마다 한 장 처리(5fps)
    size: tuple[int, int] = (640, 360)  # 처리할 때 줄일 크기 (가로, 세로)
    history_s: float = 30.0  # MOG2 history를 초로 정한다
    var_threshold: float = 16.0
    min_area: int = 150  # 줄인 크기 기준 픽셀 수
    # 이 간격 이하인 움직임은 한 구간으로 합친다. 머무는 사람이 배경으로 흡수되어
    # 도착·떠남으로 쪼개지는 것은 감수한다(시각을 보고 사람이 확인한다)
    merge_gap_s: float = 10.0
    pad_s: float = 2.0  # 구간 앞뒤 여유
    warmup_s: float = 10.0  # 처음 이 시간은 배경 학습만 한다
    # 덩어리 무늬가 배경과 이만큼 비슷하면 빛 변화로 본다. 움직임 구간에서는 빼지만,
    # 헤드라이트·깜빡이를 놓치지 않도록 light_boxes에 따로 남긴다(병렬 2단계)
    ncc_max: float = 0.8
    min_consecutive: int = 2  # 이만큼 연속한 샘플에서 잡혀야 움직임으로 센다

    @property
    def history_frames(self) -> int:
        return max(1, round(self.history_s * 1000 / self.sample_ms))


@dataclass
class MotionResult:
    segments: list[tuple[float, float]]  # (시작ms, 끝ms)
    fg_ratio_per_s: np.ndarray  # 초마다 전경 비율의 최댓값
    heatmap: np.ndarray  # 픽셀마다 전경이었던 횟수 (줄인 크기)
    background: np.ndarray  # 마지막 배경 이미지 (줄인 크기, BGR)
    duration_ms: float
    boxes: dict[float, list[tuple[int, int, int, int]]] = field(default_factory=dict)
    # 움직임으로 본 시점(ms)마다 남은 덩어리의 박스 (줄인 크기 기준, x, y, w, h)
    light_boxes: dict[float, list[tuple[int, int, int, int]]] = field(default_factory=dict)
    # 빛 변화로 걸러진 덩어리의 박스. 연속 조건 없이 그 시점 그대로 남긴다
    frame_size: tuple[int, int] = (0, 0)  # 원본 (가로, 세로). 박스를 원본 크기로 바꿀 때 쓴다


def blob_ncc(gray: np.ndarray, bg_gray: np.ndarray, contour: np.ndarray) -> float:
    """덩어리 안에서 현재 프레임과 배경의 정규화 상관(NCC).

    1에 가까우면 밝기만 바뀌고 무늬는 같다(조명 변화). 물체가 들어오면 낮아진다.
    """
    x, y, w, h = cv2.boundingRect(contour)
    inside = np.zeros((h, w), np.uint8)
    cv2.drawContours(inside, [contour - [x, y]], -1, 1, -1)
    a = gray[y : y + h, x : x + w][inside > 0].astype(np.float32)
    b = bg_gray[y : y + h, x : x + w][inside > 0].astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    # 무늬가 전혀 없으면 비교할 수 없다. 놓치지 않도록 움직임 쪽(0)으로 본다
    return float((a * b).sum()) / denom if denom > 0 else 0.0


def merge_segments(
    times_ms: list[float], gap_ms: float, pad_ms: float, end_ms: float
) -> list[tuple[float, float]]:
    """움직임 시점들을 구간으로 묶는다. 간격이 gap_ms 이하면 합치고 앞뒤에 pad_ms를 붙인다."""
    if not times_ms:
        return []
    times = sorted(times_ms)
    raw = [[times[0], times[0]]]
    for t in times[1:]:
        if t - raw[-1][1] <= gap_ms:
            raw[-1][1] = t
        else:
            raw.append([t, t])
    padded = [(max(0.0, s - pad_ms), min(end_ms, e + pad_ms)) for s, e in raw]
    merged = [padded[0]]
    for s, e in padded[1:]:  # 여유를 붙여 겹치게 된 구간을 합친다
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def detect_motion(video: Path, params: MotionParams | None = None) -> MotionResult:
    p = params or MotionParams()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"영상을 열 수 없다: {video}")

    bg = cv2.createBackgroundSubtractorMOG2(
        history=p.history_frames, varThreshold=p.var_threshold, detectShadows=True
    )
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    w, h = p.size
    heatmap = np.zeros((h, w), np.uint32)
    fg_per_s: dict[int, float] = {}
    motion_times: list[float] = []
    boxes: dict[float, list[tuple[int, int, int, int]]] = {}
    light_boxes: dict[float, list[tuple[int, int, int, int]]] = {}
    frame_size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    run: list[tuple[float, list]] = []  # 아직 조건을 못 채운 연속 샘플 (시각, 박스)
    run_len = 0  # 지금까지 이어진 연속 샘플 수

    next_ms = 0.0
    last_ms = 0.0
    while cap.grab():
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        last_ms = max(last_ms, ms)  # MEVA 영상은 마지막 프레임 몇 장의 POS_MSEC가 0으로 나온다
        if ms < next_ms - 1.0:  # 1ms 허용: 199.99ms 같은 값 때문에 한 장 건너뛰지 않게
            continue
        while next_ms <= ms + 1.0:
            next_ms += p.sample_ms
        ok, frame = cap.retrieve()
        if not ok:
            continue
        small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        mask = bg.apply(small)
        if ms < p.warmup_s * 1000:
            continue
        mask = np.where(mask == 255, 255, 0).astype(np.uint8)  # 그림자(127) 버림
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        heatmap += mask > 0
        sec = int(ms // 1000)
        fg_per_s[sec] = max(fg_per_s.get(sec, 0.0), float((mask > 0).mean()))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big = [c for c in contours if cv2.contourArea(c) >= p.min_area]
        kept: list = []
        if big:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            bg_gray = cv2.cvtColor(bg.getBackgroundImage(), cv2.COLOR_BGR2GRAY)
            light = []
            for c in big:
                (kept if blob_ncc(gray, bg_gray, c) < p.ncc_max else light).append(c)
            if light:
                light_boxes[ms] = [tuple(int(v) for v in cv2.boundingRect(c)) for c in light]
        if not kept:
            run, run_len = [], 0
            continue
        run.append((ms, [tuple(int(v) for v in cv2.boundingRect(c)) for c in kept]))
        run_len += 1
        if run_len >= p.min_consecutive:  # 조건을 채우면 쌓아 둔 샘플을 한꺼번에 넣는다
            for t, bx in run:
                motion_times.append(t)
                boxes[t] = bx
            run = []
    cap.release()

    n_sec = int(last_ms // 1000) + 1
    fg_ratio = np.zeros(n_sec, np.float32)
    for sec, r in fg_per_s.items():
        fg_ratio[sec] = r
    segments = merge_segments(
        motion_times, p.merge_gap_s * 1000, p.pad_s * 1000, last_ms
    )
    return MotionResult(
        segments=segments,
        fg_ratio_per_s=fg_ratio,
        heatmap=heatmap,
        background=bg.getBackgroundImage(),
        duration_ms=last_ms,
        boxes=boxes,
        light_boxes=light_boxes,
        frame_size=frame_size,
    )


def save_motion(path: Path, result: MotionResult, params: MotionParams, source: str) -> None:
    """구간과 덩어리 박스를 캐시에 저장한다. 박스는 줄인 크기(params.size) 기준이다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "source": source,
        "params": asdict(params),
        "frame_size": list(result.frame_size),
        "duration_ms": result.duration_ms,
        "segments": result.segments,
        "boxes": [[ms, bx] for ms, bx in sorted(result.boxes.items())],
        "light_boxes": [[ms, bx] for ms, bx in sorted(result.light_boxes.items())],
    }
    path.write_text(json.dumps(data))


def load_motion(path: Path) -> dict:
    return json.loads(path.read_text())
