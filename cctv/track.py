"""움직임 구간 안에서 YOLO로 물체를 찾아 추적하고, 움직인 트랙만 남긴다.

트랙마다 대표 장면을 잘라 격자 이미지 한 장으로 만든다(멀티모달 판단용).
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from cctv.video import video_key


@dataclass
class TrackParams:
    model: str = "weights/yolo26l.pt"
    imgsz: int = 1280
    # 추적 모드 기본값. 추적기가 낮은 점수 검출로 끊긴 트랙을 잇고,
    # 새 트랙은 bytetrack.yaml의 new_track_thresh(0.25) 이상에서만 시작한다
    conf: float = 0.1
    tracker: str = "bytetrack.yaml"
    min_move_ratio: float = 0.5  # 박스 높이의 이 비율 이상 움직여야 움직인 트랙
    min_frames: int = 3  # 이보다 짧은 트랙은 버린다
    crop_ms: float = 200.0  # 트랙마다 격자용 잘라 두기 간격(5장/초)
    # 직전에 처리한 프레임과 이 간격 이내면 건너뛴다. 30fps 영상을 15fps로 처리한다
    # (15fps 영상은 간격이 66.7ms라 건너뛰지 않는다)
    min_gap_ms: float = 60.0
    grid_n: int = 6
    crop_scale: float = 1.5  # 박스를 이만큼 넓혀 자른다
    cell: tuple[int, int] = (320, 400)  # 격자 칸 크기 (가로, 세로)
    path_points: int = 20  # 저장할 발 위치 경로 점 수


@dataclass
class Track:
    id: str
    cls: str
    conf: float
    start_ms: float
    end_ms: float
    moved: bool
    direction: str
    n_frames: int
    foot_path: list[tuple[int, int]] = field(default_factory=list)  # 박스 아래쪽 가운데
    grid: str = ""  # 격자 이미지 경로
    # 크롭 시점(crop_ms 간격)마다 (ms, x1, y1, x2, y2). 정답 대조와 구역 판정에 쓴다
    boxes: list[tuple[float, int, int, int, int]] = field(default_factory=list)
    # 병렬 2단계(cctv/refine.py). 직렬 캐시에는 없어서 기본값으로 읽힌다
    group: int = 0  # 1 둘 다, 2 YOLO만, 3 차분만, 0 직렬
    static: bool = False  # 정지 물체(순서를 뒤로)
    light: bool = False  # 차분 쪽이 빛 변화 덩어리뿐
    candidate: str = ""  # 물려받은 후보 id
    grids: list[str] = field(default_factory=list)  # 시간창마다 격자. grid는 첫 번째
    windows: list[tuple[float, float]] = field(default_factory=list)  # grids의 시간창


def direction(p0: tuple[float, float], p1: tuple[float, float], min_dist: float) -> str:
    """시작 → 끝 이동 방향. 화면 위쪽은 카메라에서 먼 쪽이다."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    if (dx * dx + dy * dy) ** 0.5 < min_dist:
        return "제자리"
    parts = []
    if abs(dy) >= 0.4 * abs(dx):
        parts.append("위" if dy < 0 else "아래")
    if abs(dx) >= 0.4 * abs(dy):
        parts.append("왼쪽" if dx < 0 else "오른쪽")
    words = " ".join(parts[::-1])  # 예: "왼쪽 아래"
    return words + ("으로" if words.endswith("쪽") else "로")


def is_moving(boxes: list[tuple[float, float, float, float]], ratio: float) -> bool:
    """박스 중심이 첫 위치에서 (중앙 박스 높이 × ratio) 이상 멀어진 적이 있으면 움직인 것."""
    if len(boxes) < 2:
        return False
    arr = np.asarray(boxes, np.float32)
    cx = (arr[:, 0] + arr[:, 2]) / 2
    cy = (arr[:, 1] + arr[:, 3]) / 2
    h = float(np.median(arr[:, 3] - arr[:, 1]))
    dist = np.sqrt((cx - cx[0]) ** 2 + (cy - cy[0]) ** 2)
    return bool(dist.max() >= ratio * h)


def crop(frame: np.ndarray, box, scale: float) -> np.ndarray:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = (x2 - x1) * scale, (y2 - y1) * scale
    side = max(w, h, 64)  # 너무 작은 박스도 주변이 보이게
    w, h = max(w, side * 0.6), max(h, side * 0.6)
    H, W = frame.shape[:2]
    a, b = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
    c, d = int(min(W, cx + w / 2)), int(min(H, cy + h / 2))
    return frame[b:d, a:c].copy()


def make_grid(
    crops: list[np.ndarray], labels: list[str], cell: tuple[int, int], cols=3
):
    """크롭들을 비율을 지켜 칸에 넣고 cols열 격자로 붙인다."""
    cw, ch = cell
    tiles = []
    for img, label in zip(crops, labels):
        t = np.zeros((ch, cw, 3), np.uint8)
        s = min(cw / img.shape[1], ch / img.shape[0])
        r = cv2.resize(
            img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s)))
        )
        y, x = (ch - r.shape[0]) // 2, (cw - r.shape[1]) // 2
        t[y : y + r.shape[0], x : x + r.shape[1]] = r
        cv2.putText(t, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(t)
    tiles += [np.zeros((ch, cw, 3), np.uint8)] * (-len(tiles) % cols)
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def pick_even(items: list, n: int) -> list:
    if len(items) <= n:
        return list(items)
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in idx]


def track_video(
    video: Path,
    segments: list[tuple[float, float]],
    grid_dir: Path,
    params: TrackParams | None = None,
    label_time=None,  # ms → 격자에 적을 문자열
) -> list[Track]:
    from ultralytics import YOLO  # 무거워서 쓸 때만 불러온다

    p = params or TrackParams()
    label_time = label_time or (lambda ms: f"{ms / 1000:.1f}s")
    model = YOLO(p.model)
    names = model.names
    grid_dir.mkdir(parents=True, exist_ok=True)
    tracks: list[Track] = []

    cap = cv2.VideoCapture(str(video))
    segs = sorted(segments)
    si = 0
    cur: dict | None = None  # 지금 구간의 트랙 기록
    last_ms = -1e9  # 직전에 처리한 프레임 시각
    key = video_key(video)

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
            if tr.moved and d["crops"]:
                chosen = pick_even(d["crops"], p.grid_n)
                grid = make_grid(
                    [c for _, c in chosen], [label_time(t) for t, _ in chosen], p.cell
                )
                path = grid_dir / f"{tr.id}.jpg"
                cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
                tr.grid = str(path)
            tracks.append(tr)

    while si < len(segs) and cap.grab():
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        while si < len(segs) and ms > segs[si][1]:  # 구간이 끝났다
            if cur is not None:
                finish_segment(si, cur)
                cur = None
            si += 1
        if si >= len(segs) or ms < segs[si][0]:
            continue
        first = cur is None
        if not first and ms - last_ms < p.min_gap_ms:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        last_ms = ms
        if first:
            cur = {}
        # 구간 첫 프레임은 persist=False로 추적기를 새로 만든다(구간 사이는 끊겨 있다)
        r = model.track(
            frame,
            imgsz=p.imgsz,
            conf=p.conf,
            tracker=p.tracker,
            persist=not first,
            verbose=False,
        )[0]
        if r.boxes is not None and r.boxes.id is not None:
            ids = r.boxes.id.int().tolist()
            xyxy = r.boxes.xyxy.tolist()
            cls = r.boxes.cls.int().tolist()
            conf = r.boxes.conf.tolist()
            for tid, b, c, cf in zip(ids, xyxy, cls, conf):
                d = cur.setdefault(
                    tid, {"boxes": [], "cls": [], "conf": [], "crops": [], "sboxes": []}
                )
                d["boxes"].append((ms, tuple(b)))
                d["cls"].append(c)
                d["conf"].append(cf)
                if not d["crops"] or ms - d["crops"][-1][0] >= p.crop_ms:
                    d["crops"].append((ms, crop(frame, b, p.crop_scale)))
                    d["sboxes"].append((round(ms, 1), *(int(v) for v in b)))
    if cur is not None:
        finish_segment(si, cur)
    cap.release()
    return tracks


def save_tracks(path: Path, tracks: list[Track], params: TrackParams) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"params": asdict(params), "tracks": [asdict(t) for t in tracks]}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))


def load_tracks(path: Path) -> list[Track]:
    data = json.loads(path.read_text())
    return [
        Track(
            **{
                **t,
                "foot_path": [tuple(p) for p in t["foot_path"]],
                "boxes": [tuple(b) for b in t.get("boxes", [])],
                "windows": [tuple(w) for w in t.get("windows", [])],
            }
        )
        for t in data["tracks"]
    ]
