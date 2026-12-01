"""후보 시간창에서만 정밀 추적하고, 시간창마다 격자 이미지를 만든다(병렬 2단계 P4).

- 정지가 아닌 ①② 후보 시간창(앞뒤 pad_s): 15fps YOLO + ByteTrack. 움직였는지(moved)는
  기록만 하고 거르지 않는다. 트랙마다 맞는 후보를 찾아 묶음·빛 변화 표시를 물려받는다.
- 추적하지 않고 잘라 쓰는 후보: ③(차분 덩어리 박스), 정지 물체(대표 박스, 차분이 생긴 시각),
  깜빡임(한 번 잡힌 검출). 같은 영상을 한 번 읽으며 함께 처리한다.
- 격자: 트랙 전체에서 6장이 아니라, 창(window_s)마다 6장. 긴 트랙은 창이 여러 개다.
  추적 구간에 걸린 정지 물체(주차된 차)의 트랙은 격자를 만들지 않는다(정지 후보가 따로 있다).
출력은 기존 Track 형식이라 meva_eval이 그대로 돈다.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cctv.candidates import Candidate
from cctv.sweep import iou_matrix
from cctv.track import (
    Track,
    TrackParams,
    crop,
    direction,
    is_moving,
    make_grid,
    pick_even,
)
from cctv.video import video_key


@dataclass
class RefineParams(TrackParams):
    pad_s: float = 2.0  # 후보 시간창 앞뒤 여유
    window_s: float = 6.0
    step_s: float = 3.0
    max_windows: int = 30  # 트랙 하나의 최대 격자 수(84초 자전거가 27개)
    max_windows_still: int = 3  # 움직이지 않은 트랙
    keep_dense: int = 30  # 크롭은 최근 이만큼만 crop_ms 간격으로, 그 앞은 1초 간격으로 줄여 둔다
    match_iou: float = 0.3  # 트랙과 후보(2fps 검출)가 같은 물체인지
    match_s: float = 1.0
    motion_crop_scale: float = 2.0  # ③은 덩어리가 작아(빛 등) 주변을 더 넣는다


def _encode(img: np.ndarray, cell) -> bytes:
    """메모리를 아끼려고 칸 크기로 줄여 JPEG로 들고 있는다."""
    cw, ch = cell
    s = min(1.0, cw / img.shape[1], ch / img.shape[0])
    if s < 1.0:
        img = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def _decode(b: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def thin(crops: list[tuple[float, bytes]], keep_dense: int, gap_ms: float = 1000.0) -> list:
    """최근 keep_dense장은 두고, 그 앞은 gap_ms 간격으로 줄인다(긴 트랙의 메모리)."""
    if len(crops) <= 2 * keep_dense:
        return crops
    old, new = crops[:-keep_dense], crops[-keep_dense:]
    kept = [old[0]]
    for c in old[1:]:
        if c[0] - kept[-1][0] >= gap_ms:
            kept.append(c)
    return kept + new


def windows(start: float, end: float, win_ms: float, step_ms: float) -> list[tuple[float, float]]:
    """[start, end]를 덮는 창들. 창보다 짧으면 창 하나."""
    if end - start <= win_ms:
        return [(start, end)]
    out = []
    s = start
    while True:
        out.append((s, s + win_ms))
        if s + win_ms >= end:
            break
        s += step_ms
    return out


def window_grids(crops, spans, p: RefineParams, label_time, path_prefix: Path, max_w: int):
    """spans 안의 창마다 크롭 6장으로 격자를 만들어 저장한다. (경로들, 창들)"""
    wins = [w for s, e in spans for w in windows(s, e, p.window_s * 1000, p.step_s * 1000)]
    wins = pick_even(wins, max_w)
    paths, used = [], []
    for k, (s, e) in enumerate(wins):
        inside = [c for c in crops if s <= c[0] <= e]
        if not inside or (len(inside) < 2 and len(wins) > 1):
            continue
        chosen = pick_even(inside, p.grid_n)
        img = make_grid([_decode(b) for _, b in chosen], [label_time(t) for t, _ in chosen], p.cell)
        path = Path(f"{path_prefix}-w{k:02d}.jpg")
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(str(path))
        used.append((round(s, 1), round(e, 1)))
    return paths, used


def match_candidates(tr_cls: str, sboxes, cands: list[Candidate], p: RefineParams) -> list[Candidate]:
    """트랙과 같은 물체인 ①② 후보들. 같은 클래스이고 ±match_s 안에서 IoU match_iou 이상."""
    if not sboxes:
        return []
    t0, t1 = sboxes[0][0], sboxes[-1][0]
    tb = np.array([b[1:] for b in sboxes], np.float32)
    tt = np.array([b[0] for b in sboxes], np.float32)
    out = []
    for c in cands:
        if c.group == 3 or c.cls != tr_cls or not c.boxes:
            continue
        cb_ = [b for b in c.boxes if t0 - p.match_s * 1000 <= b[0] <= t1 + p.match_s * 1000]
        if c.start_ms is None and c.static:
            cb_ = c.boxes[:1]  # 짝 없는 정지 물체: 자리만 본다
            near = np.ones((len(cb_), len(tt)), bool)
        else:
            if not cb_:
                continue
            ct = np.array([b[0] for b in cb_], np.float32)
            near = np.abs(ct[:, None] - tt[None, :]) <= p.match_s * 1000
        cb = np.array([b[1:] for b in cb_], np.float32)
        if ((iou_matrix(cb, tb) >= p.match_iou) & near).any():
            out.append(c)
    return out


def refine_video(
    video: Path,
    cands: list[Candidate],
    grid_dir: Path,
    params: RefineParams | None = None,
    label_time=None,
) -> list[Track]:
    from ultralytics import YOLO  # 무거워서 쓸 때만 불러온다

    p = params or RefineParams()
    label_time = label_time or (lambda ms: f"{ms / 1000:.1f}s")
    key = video_key(video)
    grid_dir.mkdir(parents=True, exist_ok=True)
    pad = p.pad_s * 1000

    # 추적할 구간: 정지가 아닌 ①② 후보 시간창(앞뒤 pad)을 겹치면 합친다
    tracked = [c for c in cands if c.group in (1, 2) and not c.static and c.start_ms is not None]
    spans = sorted((max(0.0, c.start_ms - pad), c.end_ms + pad) for c in tracked)
    segs = []
    for s, e in spans:
        if segs and s <= segs[-1][1]:
            segs[-1] = (segs[-1][0], max(segs[-1][1], e))
        else:
            segs.append((s, e))

    # 잘라 쓰는 후보의 크롭 요청: 시각 → [(후보 순번, 박스)]
    motion_c = [c for c in cands if c.start_ms is not None and (c.group == 3 or c.static)]
    req: dict[float, list[tuple[int, tuple]]] = {}
    for i, c in enumerate(motion_c):
        for ms, *b in c.boxes:
            req.setdefault(ms, []).append((i, tuple(b)))
    req_times = sorted(req)
    motion_crops: list[list[tuple[float, bytes]]] = [[] for _ in motion_c]

    model = YOLO(p.model)
    names = model.names
    tracks: list[Track] = []
    cur: dict | None = None
    si = ri = 0
    last_ms = -1e9

    def finish_segment(seg_idx: int, data: dict) -> None:
        for tid, d in data.items():
            if len(d["boxes"]) < p.min_frames:
                continue
            boxes = [b for _, b in d["boxes"]]
            feet = [((b[0] + b[2]) / 2, b[3]) for b in boxes]
            h = float(np.median([b[3] - b[1] for b in boxes]))
            cls = names[int(np.bincount(d["cls"]).argmax())]
            tr = Track(
                id=f"{key}-{seg_idx:03d}-{tid}",
                cls=cls,
                conf=round(float(np.mean(d["conf"])), 3),
                start_ms=d["boxes"][0][0],
                end_ms=d["boxes"][-1][0],
                moved=is_moving(boxes, p.min_move_ratio),
                direction=direction(feet[0], feet[-1], p.min_move_ratio * h),
                n_frames=len(boxes),
                foot_path=[(int(x), int(y)) for x, y in pick_even(feet, p.path_points)],
                boxes=d["sboxes"],
            )
            matched = match_candidates(cls, d["sboxes"], cands, p)
            moving_c = [c for c in matched if not c.static]
            whole = [(tr.start_ms, tr.end_ms)]
            if moving_c:
                tr.group, tr.static = min(c.group for c in moving_c), False
                tr.light = all(c.light for c in moving_c)
                tr.candidate = moving_c[0].id
                spans_, max_w = whole, p.max_windows if tr.moved else p.max_windows_still
            elif matched and not tr.moved:  # 주차된 차 등: 정지 후보가 따로 있어 격자를 만들지 않는다
                tr.group, tr.static, tr.candidate = 2, True, matched[0].id
                spans_, max_w = [], 0
            else:  # 훑기(2fps)가 못 본 물체
                tr.group, tr.static = 2, not tr.moved
                spans_, max_w = whole, p.max_windows if tr.moved else p.max_windows_still
            if spans_ and max_w:
                tr.grids, tr.windows = window_grids(
                    d["crops"], spans_, p, label_time, grid_dir / tr.id, max_w
                )
                tr.grid = tr.grids[0] if tr.grids else ""
            tracks.append(tr)

    cap = cv2.VideoCapture(str(video))
    while (si < len(segs) or ri < len(req_times)) and cap.grab():
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        frame = None
        # ③ 크롭: 요청 시각 이후 첫 프레임
        while ri < len(req_times) and req_times[ri] <= ms + 1.0:
            if frame is None:
                ok, frame = cap.retrieve()
                if not ok:
                    frame = None
                    break
            for i, b in req[req_times[ri]]:
                scale = p.motion_crop_scale if motion_c[i].group == 3 else p.crop_scale
                motion_crops[i].append((ms, _encode(crop(frame, b, scale), p.cell)))
            ri += 1
        # ①② 추적
        while si < len(segs) and ms > segs[si][1]:
            if cur is not None:
                finish_segment(si, cur)
                cur = None
            si += 1
        if si >= len(segs) or ms < segs[si][0]:
            continue
        first = cur is None
        if not first and ms - last_ms < p.min_gap_ms:
            continue
        if frame is None:
            ok, frame = cap.retrieve()
            if not ok:
                continue
        last_ms = ms
        if first:
            cur = {}
        r = model.track(
            frame, imgsz=p.imgsz, conf=p.conf, tracker=p.tracker, persist=not first, verbose=False
        )[0]
        if r.boxes is not None and r.boxes.id is not None:
            for tid, b, c, cf in zip(
                r.boxes.id.int().tolist(), r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()
            ):
                d = cur.setdefault(tid, {"boxes": [], "cls": [], "conf": [], "crops": [], "sboxes": []})
                d["boxes"].append((ms, tuple(b)))
                d["cls"].append(c)
                d["conf"].append(cf)
                if not d["crops"] or ms - d["crops"][-1][0] >= p.crop_ms:
                    d["crops"].append((ms, _encode(crop(frame, b, p.crop_scale), p.cell)))
                    d["crops"] = thin(d["crops"], p.keep_dense)
                    d["sboxes"].append((round(ms, 1), *(int(v) for v in b)))
    if cur is not None:
        finish_segment(si, cur)
    cap.release()

    # 잘라 쓴 후보 → 트랙 형식(id의 m은 추적하지 않았다는 뜻)
    for i, c in enumerate(motion_c):
        crops_ = motion_crops[i]
        if not crops_:
            continue
        tr = Track(
            id=f"{key}-m{i:05d}-0",
            cls=c.cls,
            conf=0.0,
            start_ms=c.start_ms,
            end_ms=c.end_ms,
            moved=False,
            direction="",
            n_frames=len(c.boxes),
            boxes=[tuple(b) for b in c.boxes],
        )
        tr.group, tr.static, tr.light, tr.candidate = c.group, c.static, c.light, c.id
        max_w = p.max_windows_still if c.static else p.max_windows
        tr.grids, tr.windows = window_grids(
            crops_, [(c.start_ms, c.end_ms)], p, label_time, grid_dir / tr.id, max_w
        )
        tr.grid = tr.grids[0] if tr.grids else ""
        tracks.append(tr)
    return tracks
