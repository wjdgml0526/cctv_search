"""사람 조각을 원본 크기로 한 장에 채운 사진(sheet)을 만든다.

예전 격자는 조각을 320×400 칸에 맞춰 늘렸다(작은 사람은 약 4배). 늘려도 정보는 늘지 않고 사진 수만 늘어서,
조각을 원본 크기로 두고 960×800 안에 들어가는 만큼 한 장에 채운다(2026-12-04 결정, 시험은 볼트 노트).
- 조각이 320×386보다 크면 그 안에 들어가게 줄인다. 시각 글자를 쓸 띠(14픽셀)를 더하면 예전 칸(320×400)과 같다.
- 한 장에 다 들어가지 않으면 다음 사진으로 넘어가고, 경계에서 동작이 잘리지 않게 앞뒤 사진은 한 순간씩 겹친다.
- 정사각형에 가깝게 늘어놓고 빈자리는 잘라 사진을 작게 보낸다. 비용은 사진 크기에 비례한다.
- 한 장에는 트랙 하나만 넣는다.

계획(어느 순간을 몇 번째 사진에 넣을지)은 트랙 박스만으로 정해서 영상을 읽지 않고, 늘 같게 나온다.
사진은 보내기 직전에 그 사진만 영상에서 잘라 만든다.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cctv.action import read_crops, source_of
from cctv.refine import RefineParams
from cctv.track import Track, pick_even
from cctv.video import real_time, start_time

MAX_W, MAX_H = 960, 800  # 사진 한 장의 최대 크기
LABEL_H = 14  # 조각 위 시각 글자 띠
CROP_W, CROP_H = 320, 400 - LABEL_H  # 조각이 이보다 크면 줄인다
FONT, FONT_SCALE = cv2.FONT_HERSHEY_SIMPLEX, 0.35
LABEL_W = cv2.getTextSize("00:00:00.0", FONT, FONT_SCALE, 1)[0][0] + 4  # 칸이 이보다 좁으면 시각이 잘린다
DENSE_MS = 190.0  # 다시 보기: 박스가 0.2초마다 있어 이 간격 이상인 순간을 모두 쓴다
OUT_DIR = Path("cache/sheets")


@dataclass(frozen=True)
class Sheet:
    path: str
    track: str
    boxes: tuple  # 담는 순간들의 (ms, x1, y1, x2, y2)
    scale: float  # 박스를 넓혀 자르는 배수
    cell: tuple[int, int]  # 칸 (가로, 세로). 세로에 글자 띠가 들어 있다
    layout: tuple[int, int]  # (열, 행)

    @property
    def span(self) -> tuple[float, float]:
        return (self.boxes[0][0], self.boxes[-1][0])

    @property
    def size(self) -> tuple[int, int]:
        return (self.cell[0] * self.layout[0], self.cell[1] * self.layout[1])


def crop_scale(t: Track) -> float:
    p = RefineParams()
    return p.motion_crop_scale if t.group == 3 else p.crop_scale


def crop_size(box, scale: float) -> tuple[float, float]:
    """track.crop()이 자를 크기(화면 가장자리에서 잘리는 것은 빼고 넉넉히)."""
    w, h = (box[3] - box[1]) * scale, (box[4] - box[2]) * scale
    side = max(w, h, 64)
    return max(w, side * 0.6) + 1, max(h, side * 0.6) + 1


def shrink(w: float, h: float) -> float:
    return min(1.0, CROP_W / w, CROP_H / h)


def cell_of(box, scale: float) -> tuple[int, int]:
    w, h = crop_size(box, scale)
    s = shrink(w, h)
    return max(LABEL_W, math.ceil(w * s)), math.ceil(h * s) + LABEL_H


def capacity(cell: tuple[int, int]) -> int:
    return (MAX_W // cell[0]) * (MAX_H // cell[1])


def layout(n: int, cell: tuple[int, int]) -> tuple[int, int]:
    """n칸을 정사각형에 가깝게 (열, 행). 같으면 조각(32픽셀) 수가 적은 쪽."""
    w, h = cell
    best = None
    for c in range(1, min(n, MAX_W // w) + 1):
        r = math.ceil(n / c)
        if r * h > MAX_H:
            continue
        W, H = c * w, r * h
        key = (max(W, H) / min(W, H), math.ceil(W / 32) * math.ceil(H / 32))
        if best is None or key < best[0]:
            best = (key, (c, r))
    if best is None:
        raise ValueError(f"{n}칸이 {MAX_W}×{MAX_H}에 들어가지 않는다: 칸 {cell}")
    return best[1]


def pack(boxes: list, scale: float) -> list[tuple[list[int], tuple[int, int]]]:
    """순간들을 앞에서부터 한 장에 들어가는 만큼 채운다. 넘치면 마지막 순간부터 다음 장을 시작한다.
    [(순간 번호들, 칸)]."""
    cells = [cell_of(b, scale) for b in boxes]
    out: list[tuple[list[int], tuple[int, int]]] = []
    cur: list[int] = []
    W = H = 0
    i = 0
    while i < len(boxes):
        w, h = max(W, cells[i][0]), max(H, cells[i][1])
        if not cur or len(cur) + 1 <= capacity((w, h)):
            cur.append(i)
            W, H = w, h
            i += 1
        else:
            out.append((cur, (W, H)))
            cur = [cur[-1]]  # 한 순간씩 겹친다. 칸은 최소 6개라 다음 순간이 반드시 들어간다
            W, H = cells[cur[0]]
    if cur:
        out.append((cur, (W, H)))
    return out


def _sheets(t: Track, boxes: list, name) -> list[Sheet]:
    video = t.id.rsplit("-", 2)[0]
    scale = crop_scale(t)
    return [
        Sheet(str(OUT_DIR / video / f"{t.id}-{name(k)}.jpg"), t.id, tuple(tuple(boxes[i]) for i in idx), scale, cell,
              layout(len(idx), cell))
        for k, (idx, cell) in enumerate(pack(boxes, scale))
    ]


def instants(t: Track) -> list:
    """예전 격자들이 담던 순간을 합친 것: 시간창마다 고르게 6개. 창이 없으면(직렬 캐시) 트랙 전체에서 6개."""
    if not t.windows:
        return pick_even(t.boxes, 6)
    seen = {}
    for s, e in t.windows:
        for b in pick_even([b for b in t.boxes if s <= b[0] <= e], 6):
            seen[b[0]] = b
    return [seen[k] for k in sorted(seen)]


def plan_track(t: Track) -> list[Sheet]:
    """처음 볼 사진들."""
    return _sheets(t, instants(t), lambda k: f"s{k:03d}")


def plan_span(t: Track, a: float, b: float) -> list[Sheet]:
    """다시 볼 사진들: 시간 [a, b]의 순간을 0.2초 간격으로 모두. 순간이 2개보다 적으면 만들지 않는다."""
    boxes = []
    for x in t.boxes:
        if a <= x[0] <= b and (not boxes or x[0] - boxes[-1][0] >= DENSE_MS):
            boxes.append(x)
    if len(boxes) < 2:
        return []
    return _sheets(t, boxes, lambda k: f"d{round(a)}-{round(b)}-{k:02d}")


def render(sheet: Sheet, crops: list, labels: list[str]) -> np.ndarray:
    W, H = sheet.cell
    cols, rows = sheet.layout
    img = np.zeros((rows * H, cols * W, 3), np.uint8)
    for i, (c, label) in enumerate(zip(crops, labels)):
        s = min(1.0, W / c.shape[1], (H - LABEL_H) / c.shape[0], shrink(c.shape[1], c.shape[0]))
        if s < 1.0:
            c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_AREA)
        y, x = (i // cols) * H, (i % cols) * W
        x0 = x + (W - c.shape[1]) // 2
        img[y + LABEL_H : y + LABEL_H + c.shape[0], x0 : x0 + c.shape[1]] = c
        cv2.putText(img, label, (x + 2, y + 11), FONT, FONT_SCALE, (0, 255, 255), 1)
    return img


def make(video: str, sheets: list[Sheet]) -> None:
    """한 영상의 사진들을 영상을 한 번 읽어 만든다. 이미 있는 사진은 건너뛴다."""
    todo = [s for s in sheets if not Path(s.path).exists()]
    if not todo:
        return
    source = source_of(video)
    start = start_time(source)
    wants = [(b, s.scale) for s in todo for b in s.boxes]
    cut = iter(read_crops(source, wants))
    for s in todo:
        crops = [next(cut) for _ in s.boxes]
        labels = [real_time(start, b[0]).strftime("%H:%M:%S.%f")[:-5] for b in s.boxes]
        out = Path(s.path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.jpg")  # 쓰다 꺼진 파일을 다 된 것으로 보지 않게
        if not cv2.imwrite(str(tmp), render(s, crops, labels), [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise RuntimeError(f"사진을 저장하지 못했다: {out}")
        tmp.rename(out)
