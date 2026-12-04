"""행동 길이에 맞춰 격자 사진을 검색할 때 새로 만든다.

미리 만든 격자는 칸 간격이 약 1.2초라 내려놓기(0.7초)처럼 짧은 행동이 칸 사이에 빠진다.
행동 길이(초)로 칸 간격 = 길이 / 2, 격자 한 장 = 칸 간격 × 5, 다음 격자까지 = 칸 간격 × 4를 정한다.
그러면 행동 동안 칸이 약 2개 찍히고, 이웃한 두 칸은 늘 같은 격자에 들어간다.
트랙 박스(0.2초 간격)를 쓰므로 YOLO를 다시 돌리지 않는다. 사진은 보낼 묶음 것만 그때 만든다.
"""

import json
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

import cv2

from cctv.refine import RefineParams, windows
from cctv.track import Track, crop, make_grid, pick_even
from cctv.video import real_time, start_time

MIN_GAP_S, MAX_GAP_S = 0.2, 2.0  # 박스가 0.2초마다 있어 그보다 촘촘히는 못 자른다
N_CELLS = 6
MAX_STILL = 3  # 움직이지 않은 트랙의 최대 격자 수. 차분만 잡은 것과 움직인 트랙은 제한이 없다
OUT_DIR = Path("cache/grids_action")
MOTION_DIR = Path("cache/motion")


@dataclass(frozen=True)
class Spacing:
    gap_s: float

    @property
    def span_s(self) -> float:
        return self.gap_s * (N_CELLS - 1)

    @property
    def step_s(self) -> float:
        return self.gap_s * (N_CELLS - 2)

    @property
    def tag(self) -> str:
        return f"g{round(self.gap_s * 1000):04d}"


def spacing_of(action_s) -> Spacing | None:
    """행동 길이 → 간격. 길이가 없거나 이상하면 None(미리 만든 격자를 쓴다)."""
    if isinstance(action_s, bool) or not isinstance(action_s, (int, float)) or not 0 < action_s < float("inf"):
        return None
    return Spacing(round(min(MAX_GAP_S, max(MIN_GAP_S, action_s / 2)), 3))


def _cells(times: list[float], s: float, e: float, gap_ms: float) -> list[int]:
    """창 안에서 s, s+gap, …에 가장 가까운 박스들의 번호."""
    inside = [i for i, t in enumerate(times) if s <= t <= e]
    if len(inside) <= N_CELLS:
        return inside
    ts = [times[i] for i in inside]
    out: list[int] = []
    for j in range(N_CELLS):
        want = s + j * gap_ms
        k = bisect_left(ts, want)
        k = min((x for x in (k - 1, k) if 0 <= x < len(ts)), key=lambda x: abs(ts[x] - want))
        if inside[k] not in out:
            out.append(inside[k])
    return out


def plan_grids(t: Track, sp: Spacing) -> dict[str, list[int]]:
    """트랙의 격자 경로 → 칸에 쓸 박스 번호들. 격자가 원래 없는 트랙은 비어 있다."""
    if not t.grids or not t.boxes:
        return {}
    times = [b[0] for b in t.boxes]
    wins = windows(times[0], times[-1], sp.span_s * 1000, sp.step_s * 1000)
    if not t.moved and t.group != 3:
        wins = pick_even(wins, MAX_STILL)
    video = t.id.rsplit("-", 2)[0]
    out = {}
    for k, (s, e) in enumerate(wins):
        idx = _cells(times, s, e, sp.gap_s * 1000)
        if idx and (len(idx) > 1 or len(wins) == 1):
            out[str(OUT_DIR / video / f"{t.id}-{sp.tag}-w{k:03d}.jpg")] = idx
    return out


def source_of(video: str) -> Path:
    """영상 이름(video_key) → 원본 영상 경로. 배경 차분 캐시에 적혀 있다."""
    return Path(json.loads((MOTION_DIR / f"{video}.json").read_text())["source"])


def read_crops(source: Path, wants: list[tuple[tuple, float]]) -> list:
    """wants: ((ms, x1, y1, x2, y2), 넓힐 배수). 그 시각 이후 첫 프레임에서 잘라 wants 순서대로 돌려준다.
    녹화기 영상은 시각으로 바로 건너뛰면 어긋날 수 있어 처음부터 읽는다."""
    order = sorted(range(len(wants)), key=lambda i: wants[i][0][0])
    out: list = [None] * len(wants)
    cap = cv2.VideoCapture(str(source))
    n = 0
    try:
        while n < len(order) and cap.grab():
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if wants[order[n]][0][0] > ms + 1.0:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            while n < len(order) and wants[order[n]][0][0] <= ms + 1.0:
                box, scale = wants[order[n]]
                out[order[n]] = crop(frame, box[1:], scale)
                n += 1
    finally:
        cap.release()
    if n < len(order):
        raise RuntimeError(f"사진을 만들 프레임을 다 읽지 못했다: {source} ({n}/{len(order)})")
    return out


class ActionGrids:
    """트랙마다 새 격자 경로를 정하고(paths), 보낼 것만 만든다(prepare)."""

    def __init__(self, tracks: list[Track], sp: Spacing):
        self.by_path: dict[str, tuple[Track, list[int]]] = {}
        self.by_track: dict[str, list[str]] = {}
        for t in tracks:
            plan = plan_grids(t, sp)
            self.by_track[t.id] = list(plan)
            self.by_path |= {p: (t, idx) for p, idx in plan.items()}

    @classmethod
    def for_spans(cls, spans: list[tuple[Track, float, float]], sp: Spacing) -> ActionGrids:
        """트랙의 정해진 시간(ms)만 간격 sp로 나눈 격자. 멈춘 물체도 장수를 줄이지 않는다."""
        out = cls([], sp)
        for t, s, e in spans:
            times = [b[0] for b in t.boxes]
            for a, b in windows(s, e, sp.span_s * 1000, sp.step_s * 1000):
                idx = _cells(times, a, b, sp.gap_s * 1000)
                if len(idx) > 1:
                    p = str(OUT_DIR / t.id.rsplit("-", 2)[0] / f"{t.id}-{sp.tag}-{round(a)}-{round(b)}.jpg")
                    out.by_path[p] = (t, idx)
                    out.by_track.setdefault(t.id, []).append(p)
        return out

    def paths(self, t: Track) -> list[str]:
        return self.by_track.get(t.id, [])

    def prepare(self, paths: list[str]) -> None:
        todo: dict[str, list[str]] = {}
        for p in paths:
            if not Path(p).exists():
                todo.setdefault(self.by_path[p][0].id.rsplit("-", 2)[0], []).append(p)
        for video, ps in todo.items():
            self._make(video, ps)

    def _make(self, key: str, paths: list[str]) -> None:
        source = source_of(key)
        start = start_time(source)
        rp = RefineParams()
        want = [(p, self.by_path[p][0].boxes[i], self.by_path[p][0].group == 3) for p in paths for i in self.by_path[p][1]]
        cut = read_crops(source, [(b, rp.motion_crop_scale if m else rp.crop_scale) for _, b, m in want])
        crops: dict[str, list[tuple[float, object]]] = {p: [] for p in paths}
        for (p, b, _), c in zip(want, cut):
            crops[p].append((b[0], c))
        for p in paths:
            self._save(p, sorted(crops[p], key=lambda x: x[0]), start, rp)

    @staticmethod
    def _save(path: str, crops: list, start, rp: RefineParams) -> None:
        labels = [real_time(start, ms).strftime("%H:%M:%S.%f")[:-5] for ms, _ in crops]
        img = make_grid([c for _, c in crops], labels, rp.cell)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.jpg")  # 쓰다 꺼진 파일을 다 된 것으로 보지 않게
        if not cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise RuntimeError(f"격자를 저장하지 못했다: {out}")
        tmp.rename(out)
