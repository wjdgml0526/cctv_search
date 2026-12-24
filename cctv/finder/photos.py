"""새 검색의 후보 단위(장면)와, 장면을 원하는 간격·범위로 찍은 사진.

장면은 "영상, 시작, 끝"과 선택으로 "볼 곳(상자), 트랙, 어디서 나왔는지"다. 트랙 사진 단위였던 예전 후보와 달리
트랙이 없는 구간(가만히 선 사람, 화면 일부)도 장면이 된다. 어떤 도구가 찾았든 같은 형식으로 넘긴다.

사진은 장면을 몇 초 간격으로, 앞뒤 몇 초까지, 어떻게(볼 곳만 자르기 / 화면 전체) 찍을지 정해서 만든다.
- 자르기(crop): 트랙 박스가 있으면 그 시각에 가장 가까운 박스(1초 안)를, 없으면 장면 상자를 넓혀 자른다.
- 화면 전체(frame): 화면을 칸 크기로 줄인다. 그 시각의 트랙 박스(없으면 장면 상자)에 빨간 테두리를 그려
  어디를 볼지 알려 준다.
- 한 장은 최대 960×800. 넘치면 다음 장으로 넘어가고, 경계에서 동작이 잘리지 않게 한 순간씩 겹친다.
- 낱장(plan_singles): judge에는 순간마다 사진 한 장씩(프레임 방식)을 보낸다. 자르기는 정사각형 320(검은 여백),
  화면 전체는 640×360(빨간 테두리)이다. 시각은 사진에 쓰지 않고 판단 질문 글에 적는다. 시험(MEVA 196장면)에서
  격자보다 정답 yes가 terra·Qwen3.6 모두 약 2배였다.
- 계획(plan)은 영상을 읽지 않고 늘 같게 나온다. 같은 계획은 같은 파일 이름이라 두 번 만들지 않는다.
- 만들기(make)는 영상마다 한 번 처음부터 읽는다. 녹화기 영상은 시각으로 바로 건너뛰면 어긋날 수 있다.

이 모듈은 예전 검색 코드(sheet, action, tools)에 기대지 않는다. 그 코드를 지워도 남는다.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from cctv.track import crop, pick_even
from cctv.video import clock, start_time_or_none

MOTION_DIR = Path("cache/motion")  # 영상 이름 → 원본 경로가 적힌 곳
OUT_DIR = Path("cache/finder/photos")
MAX_W, MAX_H = 960, 800  # 사진 한 장의 최대 크기
LABEL_H = 14  # 칸 위 시각 글자 띠
CROP_CELL = (320, 386)  # 자른 조각이 이보다 크면 줄인다
FRAME_CELL = (480, 270)  # 화면 전체를 줄일 크기(16:9 기준 한 장에 2×2)
CROP_SCALE = 1.5  # 박스를 넓혀 자르는 배수(전처리 사진과 같다)
FONT, FONT_SCALE = cv2.FONT_HERSHEY_SIMPLEX, 0.35
LABEL_W = cv2.getTextSize("00:00:00.0", FONT, FONT_SCALE, 1)[0][0] + 4  # 칸이 이보다 좁으면 시각이 잘린다
MIN_STEP_MS = 50.0
BOX_GAP_MS = 1000.0  # 트랙 박스를 이보다 먼 시각에는 쓰지 않는다
SEEK_MIN_MS = 10_000.0  # 다음 시각이 이보다 멀면 건너뛴다
SEEK_BACK_MS = 3000.0  # 건너뛸 때 목표보다 이만큼 앞에 내린다
FRAME_TOL_MS = 1.0  # 이만큼 앞의 프레임은 그 시각 프레임으로 친다
SINGLE_CROP = 320  # 낱장 자르기: 정사각형 한 변
SINGLE_FRAME = (640, 360)  # 낱장 화면 전체


@dataclass(frozen=True)
class Scene:
    video: str  # 영상 이름(videos.key)
    start_ms: float
    end_ms: float
    box: tuple[int, int, int, int] | None = None  # 볼 곳(원본 좌표). 없으면 화면 전체
    track: str | None = None  # 트랙 id(있으면 사진이 박스를 따라간다)
    source: str = ""  # 어디서 나왔는지(예: clip, pose, code:3)
    note: str = ""  # 찾은 도구가 남긴 설명
    extra: dict = field(default_factory=dict, compare=False, hash=False)  # 도구가 붙인 열(점수 등)

    def __post_init__(self):
        if self.end_ms < self.start_ms:
            raise ValueError(f"장면 끝이 시작보다 앞이다: {self.start_ms} > {self.end_ms}")
        if self.box is not None:
            object.__setattr__(self, "box", tuple(int(v) for v in self.box))

    @property
    def id(self) -> str:
        """같은 영상·시간·상자·트랙이면 같은 번호(어느 도구가 찾았든)."""
        key = json.dumps([self.video, round(self.start_ms), round(self.end_ms), self.box, self.track])
        return hashlib.sha1(key.encode()).hexdigest()[:10]

    def to_dict(self) -> dict:
        return asdict(self) | {"id": self.id}

    @classmethod
    def from_dict(cls, d: dict) -> Scene:
        d = {k: v for k, v in d.items() if k != "id"}
        if d.get("box") is not None:
            d["box"] = tuple(d["box"])
        return cls(**d)


@dataclass(frozen=True)
class Shot:
    ms: float
    box: tuple[int, int, int, int] | None  # 자를 곳. None이면 화면 전체
    mark: tuple[int, int, int, int] | None = None  # 화면 전체 사진에 테두리로 그릴 곳


@dataclass(frozen=True)
class Photo:
    path: str
    video: str
    scene: str  # 장면 id
    shots: tuple[Shot, ...]
    cell: tuple[int, int]  # 칸 (가로, 세로). 세로에 글자 띠가 들어 있다(낱장은 띠 없음)
    layout: tuple[int, int]  # (열, 행)
    single: bool = False  # 낱장(순간 하나, 시각 글자 없음)

    @property
    def span(self) -> tuple[float, float]:
        return (self.shots[0].ms, self.shots[-1].ms)

    @property
    def size(self) -> tuple[int, int]:
        return (self.cell[0] * self.layout[0], self.cell[1] * self.layout[1])

    @property
    def tokens(self) -> int:
        """보낼 때 입력 토큰 어림: 32픽셀 조각 수 × 1.2(볼트 실측에서 terra도 이 식과 맞았다). 비용 예약에 쓴다."""
        w, h = self.size
        return math.ceil(math.ceil(w / 32) * math.ceil(h / 32) * 1.2)


# --- 계획 (영상을 읽지 않는다) ---


def times(scene: Scene, step_ms: float, pad_ms: float = 0.0, duration_ms: float | None = None,
          max_shots: int | None = None) -> list[float]:
    """찍을 시각들: [시작 - 앞 여유, 끝 + 뒤 여유]를 step_ms 간격으로. 끝 시각은 늘 넣는다.
    max_shots를 넘으면 고르게 줄인다(처음과 끝은 남는다)."""
    if step_ms < MIN_STEP_MS:
        raise ValueError(f"사진 간격은 {MIN_STEP_MS:.0f}ms 이상이어야 한다: {step_ms}")
    a = max(0.0, scene.start_ms - pad_ms)
    b = scene.end_ms + pad_ms
    if duration_ms is not None:
        b = min(b, duration_ms)
    if b < a:
        return []
    n = int((b - a) // step_ms)
    out = [round(a + i * step_ms, 1) for i in range(n + 1)]
    if out[-1] < round(b, 1):  # 끝 시각은 늘 넣는다. 마지막 칸과 너무 가까우면(간격 절반 미만) 그 칸을 옮긴다
        if b - out[-1] >= step_ms / 2:
            out.append(round(b, 1))
        else:
            out[-1] = round(b, 1)
    if max_shots is not None and len(out) > max_shots:
        out = pick_even(out, max_shots)
    return out


def box_at(boxes: list, ms: float, max_gap_ms: float = BOX_GAP_MS) -> tuple[int, int, int, int] | None:
    """트랙 박스들[(ms, x1, y1, x2, y2)] 중 ms에 가장 가까운 것. max_gap_ms보다 멀면 None."""
    best = min(boxes, key=lambda b: abs(b[0] - ms), default=None)
    if best is None or abs(best[0] - ms) > max_gap_ms:
        return None
    return tuple(int(v) for v in best[1:5])


def _crop_size(box, scale: float = CROP_SCALE) -> tuple[float, float]:
    """track.crop()이 자를 크기(화면 가장자리에서 잘리는 것은 빼고 넉넉히)."""
    w, h = (box[2] - box[0]) * scale, (box[3] - box[1]) * scale
    side = max(w, h, 64)
    return max(w, side * 0.6) + 1, max(h, side * 0.6) + 1


def _fit(w: float, h: float, cell_max: tuple[int, int]) -> tuple[int, int]:
    """(w, h)를 cell_max 안에 들어가게 줄인 칸(글자 띠 포함)."""
    s = min(1.0, cell_max[0] / w, cell_max[1] / h)
    return max(LABEL_W, math.ceil(w * s)), math.ceil(h * s) + LABEL_H


def _capacity(cell: tuple[int, int]) -> int:
    return (MAX_W // cell[0]) * (MAX_H // cell[1])


def layout(n: int, cell: tuple[int, int]) -> tuple[int, int]:
    """n칸을 정사각형에 가깝게 (열, 행). 같으면 32픽셀 조각 수가 적은 쪽."""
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


def _pack(cells: list[tuple[int, int]]) -> list[tuple[list[int], tuple[int, int]]]:
    """앞에서부터 한 장에 들어가는 만큼 채운다. 넘치면 마지막 순간부터 다음 장을 시작한다(한 순간 겹침)."""
    out: list[tuple[list[int], tuple[int, int]]] = []
    cur: list[int] = []
    W = H = 0
    i = 0
    while i < len(cells):
        w, h = max(W, cells[i][0]), max(H, cells[i][1])
        if not cur or len(cur) + 1 <= _capacity((w, h)):
            cur.append(i)
            W, H = w, h
            i += 1
        elif len(cur) == 1:  # 한 장에 한 칸뿐이면 겹치면 끝나지 않는다: 겹치지 않고 넘어간다
            out.append((cur, (W, H)))
            cur, W, H = [], 0, 0
        else:
            out.append((cur, (W, H)))
            cur = [cur[-1]]
            W, H = cells[cur[0]]
    if cur:
        out.append((cur, (W, H)))
    return out


def plan(scene: Scene, step_ms: float = 1000.0, pad_ms: float = 0.0, mode: str = "crop", boxes: list | None = None,
         max_shots: int | None = None, duration_ms: float | None = None, frame_size: tuple[int, int] = (1920, 1080),
         out_dir: Path | None = None) -> list[Photo]:
    """장면을 찍을 사진들. mode: crop(볼 곳만) 또는 frame(화면 전체). boxes: 따라갈 트랙 박스.
    frame_size는 화면 전체 칸 크기를 정할 때만 쓴다(영상을 읽지 않으려고 받는다)."""
    if mode not in ("crop", "frame"):
        raise ValueError(f"mode는 crop 또는 frame: {mode}")
    shots, cells = [], []
    for t in times(scene, step_ms, pad_ms, duration_ms, max_shots):
        b = (box_at(boxes, t) if boxes else None) or scene.box
        if mode == "frame":
            shots.append(Shot(t, None, b))
            cells.append(_fit(*frame_size, FRAME_CELL))
            continue
        if b is None:
            raise ValueError(f"자를 곳이 없다(트랙 박스도 장면 상자도 없음): 장면 {scene.id} {t}ms. mode='frame'을 쓴다")
        shots.append(Shot(t, b))
        cells.append(_fit(*_crop_size(b), CROP_CELL))
    out_dir = out_dir or OUT_DIR
    photos = []
    for idx, cell in _pack(cells):
        ss = tuple(shots[i] for i in idx)
        lay = layout(len(ss), cell)
        key = json.dumps([[s.ms, s.box, s.mark] for s in ss] + [cell, lay])
        name = f"{scene.id}-{hashlib.sha1(key.encode()).hexdigest()[:10]}.jpg"
        photos.append(Photo(str(out_dir / scene.video / name), scene.video, scene.id, ss, cell, lay))
    return photos


def plan_singles(scene: Scene, step_ms: float = 1000.0, pad_ms: float = 0.0, mode: str = "crop",
                 boxes: list | None = None, max_shots: int | None = None, duration_ms: float | None = None,
                 out_dir: Path | None = None) -> list[Photo]:
    """장면의 순간마다 낱장 하나씩(judge의 프레임 방식). 시각·박스 고르기는 plan()과 같다."""
    if mode not in ("crop", "frame"):
        raise ValueError(f"mode는 crop 또는 frame: {mode}")
    out_dir = out_dir or OUT_DIR
    photos = []
    for t in times(scene, step_ms, pad_ms, duration_ms, max_shots):
        b = (box_at(boxes, t) if boxes else None) or scene.box
        if mode == "frame":
            shot, cell = Shot(t, None, b), SINGLE_FRAME
        else:
            if b is None:
                raise ValueError(f"자를 곳이 없다(트랙 박스도 장면 상자도 없음): 장면 {scene.id} {t}ms. mode='frame'을 쓴다")
            shot, cell = Shot(t, b), (SINGLE_CROP, SINGLE_CROP)
        key = json.dumps(["single", shot.ms, shot.box, shot.mark, cell])
        name = f"{scene.id}-s{hashlib.sha1(key.encode()).hexdigest()[:10]}.jpg"
        photos.append(Photo(str(out_dir / scene.video / name), scene.video, scene.id, (shot,), cell, (1, 1), single=True))
    return photos


def plan_times(video: str, at_ms: list[float], mode: str = "frame", box: tuple | None = None,
               frame_size: tuple[int, int] = (1920, 1080), out_dir: Path | None = None) -> list[Photo]:
    """정해진 시각들을 한 장에 담는다(계획 LLM이 화면을 직접 볼 때). crop이면 box를 자른다."""
    if not at_ms:
        return []
    ts = sorted(round(float(t), 1) for t in at_ms)
    scene = Scene(video, ts[0], ts[-1], box=box)
    if mode == "crop" and box is None:
        raise ValueError("crop에는 box가 필요하다")
    shots = [Shot(t, None, scene.box) if mode == "frame" else Shot(t, scene.box) for t in ts]
    cell = _fit(*frame_size, FRAME_CELL) if mode == "frame" else _fit(*_crop_size(scene.box), CROP_CELL)
    out_dir = out_dir or OUT_DIR
    photos = []
    for idx, c in _pack([cell] * len(shots)):
        ss = tuple(shots[i] for i in idx)
        lay = layout(len(ss), c)
        key = json.dumps([[x.ms, x.box, x.mark] for x in ss] + [c, lay])
        name = f"look-{hashlib.sha1(key.encode()).hexdigest()[:12]}.jpg"
        photos.append(Photo(str(out_dir / video / name), video, scene.id, ss, c, lay))
    return photos


# --- 만들기 (영상을 읽는다) ---


def source_of(video: str, motion_dir: Path | None = None) -> Path:
    """영상 이름 → 원본 경로(전처리 motion 결과에 적혀 있다)."""
    return Path(json.loads(((motion_dir or MOTION_DIR) / f"{video}.json").read_text())["source"])


def probe(source: Path) -> tuple[tuple[int, int], float | None]:
    """((가로, 세로), 길이 ms). 길이는 헤더 값이라 녹화기 영상에서는 틀릴 수 있어 참고만 한다."""
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise OSError(f"영상을 열 수 없다: {source}")
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        return size, (n / fps * 1000 if fps > 0 and n > 0 else None)
    finally:
        cap.release()


def _seek(cap: cv2.VideoCapture, target_ms: float) -> None:
    """target_ms보다 SEEK_BACK_MS 앞으로 건너뛴다. 건너뛴 곳이 target을 넘으면 더 앞으로, 그래도 넘으면 처음으로.
    건너뛴 뒤에는 순서대로 읽으며 POS_MSEC로 시각을 맞추므로, 키프레임에 떨어져도 고르는 프레임은 같다."""
    back = SEEK_BACK_MS
    for _ in range(3):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, target_ms - back))
        if not cap.grab():
            break
        if cap.get(cv2.CAP_PROP_POS_MSEC) <= target_ms - FRAME_TOL_MS:
            return  # 방금 읽은 한 장은 목표보다 앞이라 버려도 된다
        back *= 4
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)


def read_frames(source: Path, ms_list: list[float]) -> dict[float, np.ndarray]:
    """각 시각 이후 첫 프레임. 영상 끝을 넘은 시각이 있으면 오류(plan에 duration_ms를 주면 생기지 않는다).
    다음 시각이 SEEK_MIN_MS보다 멀면 그 근처로 건너뛴다(1시간 영상 끝까지 처음부터 읽으면 40초 걸렸다)."""
    want = sorted(set(ms_list))
    out: dict[float, np.ndarray] = {}
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise OSError(f"영상을 열 수 없다: {source}")
    i = 0
    ms = 0.0
    sought = None  # 같은 목표로 두 번 건너뛰지 않는다(MEVA 끝 몇 장은 POS_MSEC가 0으로 나온다)
    try:
        while i < len(want):
            if want[i] - ms > SEEK_MIN_MS and sought != want[i]:
                _seek(cap, want[i])
                sought = want[i]
            if not cap.grab():
                break
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if want[i] > ms + FRAME_TOL_MS:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            while i < len(want) and want[i] <= ms + FRAME_TOL_MS:
                out[want[i]] = frame
                i += 1
    finally:
        cap.release()
    if i < len(want):
        raise RuntimeError(f"영상 끝({ms:.0f}ms)을 넘은 시각이 있다: {want[i]:.0f}ms 등 {len(want) - i}개 ({source})")
    return out


def _mark(f: np.ndarray, box) -> np.ndarray:
    f = f.copy()
    if box is not None:
        x1, y1, x2, y2 = box
        t = max(2, round(f.shape[1] / 400))
        cv2.rectangle(f, (x1, y1), (x2, y2), (0, 0, 255), t)
    return f


def _letterbox(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """비율을 지켜 size 안에 넣고 남는 곳은 검게 둔다."""
    W, H = size
    h, w = img.shape[:2]
    k = min(W / w, H / h)
    nw, nh = max(1, round(w * k)), max(1, round(h * k))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    out = np.zeros((H, W, 3), np.uint8)
    out[(H - nh) // 2:(H - nh) // 2 + nh, (W - nw) // 2:(W - nw) // 2 + nw] = img
    return out


def render_single(photo: Photo, frames: dict[float, np.ndarray]) -> np.ndarray:
    """낱장: 자르기는 정사각형 여백 후 한 변으로, 화면 전체는 테두리를 그려 칸 크기로(시각 글자 없음)."""
    s = photo.shots[0]
    f = frames[s.ms]
    c = _mark(f, s.mark) if s.box is None else crop(f, s.box, CROP_SCALE)
    return _letterbox(c, photo.cell)


def render(photo: Photo, frames: dict[float, np.ndarray], start=None) -> np.ndarray:
    if photo.single:
        return render_single(photo, frames)
    W, H = photo.cell
    cols, rows = photo.layout
    img = np.zeros((rows * H, cols * W, 3), np.uint8)
    for i, s in enumerate(photo.shots):
        f = frames[s.ms]
        if s.box is None:
            c = _mark(f, s.mark)
        else:
            c = crop(f, s.box, CROP_SCALE)
        k = min(1.0, W / c.shape[1], (H - LABEL_H) / c.shape[0])
        if k < 1.0:
            c = cv2.resize(c, (max(1, int(c.shape[1] * k)), max(1, int(c.shape[0] * k))), interpolation=cv2.INTER_AREA)
        y, x = (i // cols) * H, (i % cols) * W
        x0 = x + (W - c.shape[1]) // 2
        img[y + LABEL_H : y + LABEL_H + c.shape[0], x0 : x0 + c.shape[1]] = c
        cv2.putText(img, clock(start, s.ms, tenths=True), (x + 2, y + 11), FONT, FONT_SCALE, (0, 255, 255), 1)
    return img


def make(photos: list[Photo], source_for=source_of) -> list[str]:
    """없는 사진만 영상마다 한 번 읽어 만들고, 만든 경로를 돌려준다."""
    todo = [p for p in photos if not Path(p.path).exists()]
    by: dict[str, list[Photo]] = {}
    for p in todo:
        by.setdefault(p.video, []).append(p)
    made = []
    for video, ps in by.items():
        source = source_for(video)
        start = start_time_or_none(source)
        frames = read_frames(source, [s.ms for p in ps for s in p.shots])
        for p in ps:
            out = Path(p.path)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.jpg")  # 쓰다 꺼진 파일을 다 된 것으로 보지 않게
            if not cv2.imwrite(str(tmp), render(p, frames, start), [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise RuntimeError(f"사진을 저장하지 못했다: {out}")
            tmp.rename(out)
            made.append(p.path)
    return made
