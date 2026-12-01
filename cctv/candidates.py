"""배경 차분 덩어리와 YOLO 훑기 검출을 합쳐 판단할 후보를 만든다(병렬 2단계 P3).

1. 각각을 "사건"으로 묶는다: 같은 종류, 시간 간격 gap_s 이하, 넓힌 박스가 겹치면 같은 사건.
2. YOLO 사건과 차분 사건이 ±match_s 안에서 박스(match_expand배로 넓힘)가 겹치면 짝이다.
3. 묶음: ① 둘 다 ② YOLO만 ③ 차분만. 거르지 않고 묶음과 표시(정지, 빛 변화)로 순서만 정한다.
   - 정지한 YOLO 사건(주차된 차)은 짝이 된 차분 사건마다 ① 후보를 만든다(그 순간만 볼 것이 있다).
     박스는 대표 박스 하나를 그 시각들에 둔다(추적하지 않고 잘라 쓴다).
     짝이 없으면 시간창 없는 ② 후보로 기록만 한다(화면에서 아무것도 바뀌지 않았다).
   - 정지 물체하고만 짝이 된 차분 사건은 ③으로도 남긴다(그 앞을 다른 것이 지나갔을 수 있다).
   - 차분 짝 없이 한 번만 잡힌 YOLO 사건은 깜빡임으로 보고 정지처럼 뒤로 민다.
"""

import json
from bisect import bisect_left
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 (원본 크기)


@dataclass
class CandParams:
    gap_s: float = 2.0  # 사건 묶기: 이 간격 이하면 같은 사건
    yolo_link_expand: float = 2.0  # 2fps라 한 표본 사이에 박스 크기만큼 움직일 수 있다
    motion_link_expand: float = 1.5
    match_s: float = 1.0  # "둘 다": 이 시간 안의 검출·덩어리끼리 비교
    match_expand: float = 1.2  # "둘 다": 박스를 이만큼 넓혀 겹치면 짝
    static_frac: float = 0.5  # 사건 검출의 이 비율 이상이 정지면 정지 사건
    flicker_max: int = 1  # 차분 짝 없는 YOLO 사건의 검출이 이 수 이하면 깜빡임으로 보고 뒤로 민다


@dataclass
class Event:
    kind: str  # YOLO 클래스 이름, 또는 "motion" / "light"
    points: list[tuple[float, Box]] = field(default_factory=list)
    n_static: int = 0

    @property
    def start(self) -> float:
        return self.points[0][0]

    @property
    def end(self) -> float:
        return self.points[-1][0]


@dataclass
class Candidate:
    id: str
    group: int  # 1 둘 다, 2 YOLO만, 3 차분만
    cls: str  # YOLO 클래스(③은 "")
    static: bool
    light: bool  # 차분 쪽이 모두 빛 변화 덩어리
    start_ms: float | None  # 시간창. None이면 볼 것이 없다(정지, 짝 없음)
    end_ms: float | None
    boxes: list[tuple[float, float, float, float, float]] = field(default_factory=list)
    # (ms, x1, y1, x2, y2). ①②는 YOLO 검출, ③은 차분 덩어리


def expand(b: Box, s: float) -> Box:
    cx, cy, w, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) * s, (b[3] - b[1]) * s
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def overlaps(a: Box, b: Box) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def link_events(
    points: list[tuple[float, str, Box, bool]], gap_ms: float, link_expand: float
) -> list[Event]:
    """(ms, 종류, 박스, 정지) 점들을 사건으로 묶는다. 시간 순으로 가장 가까운 사건에 붙인다."""
    events: list[Event] = []
    active: list[Event] = []
    for ms, kind, box, static in sorted(points, key=lambda x: x[0]):
        active = [e for e in active if ms - e.end <= gap_ms]
        best = None
        for e in active:
            if e.kind != kind:
                continue
            last = e.points[-1][1]
            if overlaps(expand(last, link_expand), box):
                d = abs((last[0] + last[2]) - (box[0] + box[2])) + abs((last[1] + last[3]) - (box[1] + box[3]))
                if best is None or d < best[0]:
                    best = (d, e)
        if best is None:
            e = Event(kind)
            events.append(e)
            active.append(e)
        else:
            e = best[1]
        e.points.append((ms, box))
        e.n_static += static
    return events


def motion_points(motion: dict) -> list[tuple[float, str, Box, bool]]:
    """motion 캐시(줄인 크기 x, y, w, h)를 원본 크기 xyxy 점으로."""
    sw, sh = motion["params"]["size"]
    fw, fh = motion["frame_size"]
    kx, ky = fw / sw, fh / sh
    pts = []
    for key, kind in (("boxes", "motion"), ("light_boxes", "light")):
        for ms, bxs in motion.get(key, []):
            for x, y, w, h in bxs:
                pts.append((ms, kind, (x * kx, y * ky, (x + w) * kx, (y + h) * ky), False))
    return pts


def sweep_points(samples) -> list[tuple[float, str, Box, bool]]:
    return [(ms, d[0], tuple(d[2:6]), bool(d[6])) for ms, dets in samples for d in dets]


def is_match(y: Event, m: Event, match_ms: float, s: float) -> bool:
    if y.start - match_ms > m.end or m.start - match_ms > y.end:
        return False
    # 주차된 차처럼 긴 사건이 있어서, 짧은 쪽 점마다 긴 쪽에서 시간이 가까운 점만 찾는다
    short, long_ = (y, m) if len(y.points) <= len(m.points) else (m, y)
    times = [ms for ms, _ in long_.points]
    for ms, b in short.points:
        b = expand(b, s)
        k = bisect_left(times, ms - match_ms)
        while k < len(times) and times[k] <= ms + match_ms:
            if overlaps(b, expand(long_.points[k][1], s)):
                return True
            k += 1
    return False


def build_candidates(key: str, motion: dict, samples, p: CandParams | None = None) -> list[Candidate]:
    p = p or CandParams()
    gap = p.gap_s * 1000
    yolo = link_events(sweep_points(samples), gap, p.yolo_link_expand)
    mot = link_events(motion_points(motion), gap, p.motion_link_expand)
    static_y = [y.n_static >= p.static_frac * len(y.points) for y in yolo]
    matched: dict[int, list[int]] = {}
    used = set()  # 움직이는 YOLO 사건과 짝이 된 차분 사건
    for yi, y in enumerate(yolo):
        for mi, m in enumerate(mot):
            if is_match(y, m, p.match_s * 1000, p.match_expand):
                matched.setdefault(yi, []).append(mi)
                if not static_y[yi]:
                    used.add(mi)

    def boxes_of(ev: Event):
        return [(round(ms, 1), *(int(v) for v in b)) for ms, b in ev.points]

    def fixed_box(y: Event, m: Event):
        """정지 물체: 자리는 그대로라 대표 박스 하나를, 차분이 생긴 시각마다 둔다(P4에서 잘라 쓴다)."""
        b = np.median(np.array([b for _, b in y.points], np.float32), axis=0)
        return [(round(ms, 1), *(int(v) for v in b)) for ms, _ in m.points]

    cands: list[Candidate] = []
    for yi, y in enumerate(yolo):
        ms_ = [mot[i] for i in matched.get(yi, [])]
        if static_y[yi]:
            for m in ms_:  # 정지 물체는 바뀐 순간만 본다
                cands.append(Candidate("", 1, y.kind, True, m.kind == "light", m.start, m.end, fixed_box(y, m)))
            if not ms_:
                cands.append(Candidate("", 2, y.kind, True, False, None, None, boxes_of(y)[:1]))
            continue
        light = bool(ms_) and all(m.kind == "light" for m in ms_)
        # 짝 없이 한 번만 잡힌 검출은 신뢰도 기준 근처에서 깜빡이는 것이 많다(분리수거함 거치대 등).
        # 거르지 않고 정지처럼 뒤로 민다
        flicker = not ms_ and len(y.points) <= p.flicker_max
        start = min([y.start] + [m.start for m in ms_])
        end = max([y.end] + [m.end for m in ms_])
        cands.append(Candidate("", 1 if ms_ else 2, y.kind, flicker, light, start, end, boxes_of(y)))
    # 정지 물체하고만 짝이 된 차분 사건도 ③으로 남긴다: 그 앞을 다른 것(고양이)이 지나갔을 수 있다
    for mi, m in enumerate(mot):
        if mi not in used:
            cands.append(Candidate("", 3, "", False, m.kind == "light", m.start, m.end, boxes_of(m)))
    cands.sort(key=lambda c: (c.start_ms is None, c.start_ms or 0.0))
    for i, c in enumerate(cands):
        c.id = f"{key}-c{i:05d}"
    return cands


def save_candidates(path: Path, cands: list[Candidate], params: CandParams) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"params": asdict(params), "candidates": [asdict(c) for c in cands]}
    path.write_text(json.dumps(data, ensure_ascii=False))


def load_candidates(path: Path) -> list[Candidate]:
    return [
        Candidate(**{**c, "boxes": [tuple(b) for b in c["boxes"]]})
        for c in json.loads(path.read_text())["candidates"]
    ]
