"""자세 계산 함수: scan_pose가 저장한 관절점(cache/pose/<영상>.json)에서 손·몸 동작을 찾는다.

run_code(격리 실행)에서 LLM이 매번 같은 계산을 새로 짜지 않게 모아 둔다. GPU·모델 없이 저장된 숫자만 쓴다.
    from cctv.finder import pose_features as pf
    data = json.load(open(manifest["videos"][v]["pose"]))
    tracks = pf.link(pf.people(data))
    scenes = pf.to_scenes(v, pf.spans(tracks, lambda p: pf.wrist_to_hip(p) < 0.35))

저장 형식은 pose.py 맨 위 설명을 따른다: 사람마다 [conf, x1, y1, x2, y2, (kx, ky, kc) × 17], kc는 0~100.
샘플끼리 사람을 잇지 않고 저장해서, 시간에 걸친 판단(넘어짐 등)은 link로 먼저 잇는다.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import hypot

NAMES = ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
         "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
KP = {n: i for i, n in enumerate(NAMES)}
MIN_KC = 30  # 이보다 확신도가 낮은 관절은 없는 것으로 본다

Point = tuple[float, float]
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Person:
    ms: float
    conf: float
    box: Box
    kps: tuple[tuple[int, int, int], ...]  # 17개 (x, y, 확신도 0~100)

    @classmethod
    def from_row(cls, ms: float, row: list) -> Person:
        k = row[5:]
        kps = tuple((int(k[i]), int(k[i + 1]), int(k[i + 2])) for i in range(0, min(len(k), 51), 3))
        return cls(float(ms), float(row[0]), tuple(int(v) for v in row[1:5]), kps)

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]


def people(data: dict) -> list[tuple[float, list[Person]]]:
    """pose 파일 → [(ms, [사람, ...]), ...] 시간 순."""
    return [(float(ms), [Person.from_row(ms, r) for r in rows]) for ms, rows in data.get("samples", [])]


def kp(p: Person, name: str, min_kc: int = MIN_KC) -> Point | None:
    i = KP[name]
    if i >= len(p.kps):
        return None
    x, y, c = p.kps[i]
    return (float(x), float(y)) if c >= min_kc else None


def _mid(a: Point | None, b: Point | None) -> Point | None:
    if a and b:
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    return a or b


def _dist(a: Point, b: Point) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def torso(p: Person) -> float | None:
    """어깨 가운데~엉덩이 가운데 길이(px). 거리를 사람 크기로 나눌 때 쓴다."""
    s = _mid(kp(p, "l_shoulder"), kp(p, "r_shoulder"))
    h = _mid(kp(p, "l_hip"), kp(p, "r_hip"))
    if s and h:
        d = _dist(s, h)
        return d if d > 1 else None
    return None


def wrist_to_hip(p: Person) -> float:
    """두 손목 중 같은 쪽 엉덩이에 더 가까운 쪽의 거리 / 몸통 길이. 주머니에 손을 넣는 순간 작아진다.
    잴 수 없으면 inf."""
    t = torso(p)
    if t is None:
        return float("inf")
    best = float("inf")
    for side in ("l", "r"):
        w, h = kp(p, f"{side}_wrist"), kp(p, f"{side}_hip")
        if w and h:
            best = min(best, _dist(w, h) / t)
    return best


def wrists(p: Person) -> list[Point]:
    return [w for w in (kp(p, "l_wrist"), kp(p, "r_wrist")) if w]


def in_box(pt: Point, box: Box) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def hand_in(p: Person, box: Box) -> bool:
    """손목 하나라도 box(구역 상자, 원본 좌표) 안에 있으면 True."""
    return any(in_box(w, box) for w in wrists(p))


def wrist_below_knee(p: Person) -> bool:
    """손목이 무릎보다 아래(화면에서 더 큰 y). 바닥에 물건을 내려놓거나 집을 때."""
    knee = _mid(kp(p, "l_knee"), kp(p, "r_knee"))
    return bool(knee) and any(w[1] > knee[1] for w in wrists(p))


# --- 시간 잇기 ---


def iou(a: Box, b: Box) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def link(samples: list[tuple[float, list[Person]]], iou_min: float = 0.3,
         max_gap_ms: float = 1500.0) -> list[list[Person]]:
    """샘플마다 따로 저장된 사람을 상자 겹침(IoU)으로 이어 사람별 시간 줄로 만든다. 욕심쟁이 방식이라
    사람이 엇갈리면 바뀔 수 있다(정밀 추적이 필요하면 준비 단계 트랙을 쓴다)."""
    tracks: list[list[Person]] = []
    for ms, ps in samples:
        live = [t for t in tracks if ms - t[-1].ms <= max_gap_ms]
        pairs = sorted(((iou(t[-1].box, p.box), ti, pi) for ti, t in enumerate(live) for pi, p in enumerate(ps)),
                       reverse=True)
        used_t, used_p = set(), set()
        for v, ti, pi in pairs:
            if v < iou_min:
                break
            if ti in used_t or pi in used_p:
                continue
            live[ti].append(ps[pi])
            used_t.add(ti)
            used_p.add(pi)
        tracks += [[p] for pi, p in enumerate(ps) if pi not in used_p]
    return tracks


def spans(tracks: Iterable[list[Person]], test: Callable[[Person], bool], min_hits: int = 1,
          gap_ms: float = 1000.0, pad_ms: float = 500.0) -> list[dict]:
    """사람 줄마다 test가 참인 순간을 gap_ms 안이면 한 구간으로 묶는다.
    → [{start_ms, end_ms, box(구간 동안 상자들을 합친 것), hits}]"""
    out = []
    for t in tracks:
        cur: list[Person] = []
        for p in t:
            if test(p):
                if cur and p.ms - cur[-1].ms > gap_ms:
                    out.append(_span(cur, pad_ms))
                    cur = []
                cur.append(p)
        if cur:
            out.append(_span(cur, pad_ms))
    return [s for s in out if s["hits"] >= min_hits]


def _span(ps: list[Person], pad_ms: float) -> dict:
    return {"start_ms": max(0.0, ps[0].ms - pad_ms), "end_ms": ps[-1].ms + pad_ms,
            "box": [min(p.box[0] for p in ps), min(p.box[1] for p in ps),
                    max(p.box[2] for p in ps), max(p.box[3] for p in ps)],
            "hits": len(ps)}


def falls(track: list[Person], window_ms: float = 2000.0, stand: float = 1.3, lie: float = 0.9,
          drop: float = 0.3) -> list[dict]:
    """넘어짐 후보: window_ms 안에 상자 세로/가로 비율이 stand 이상에서 lie 이하로 바뀌고, 상자 위쪽이
    서 있을 때 키의 drop배 이상 내려간 순간. → [{start_ms, end_ms, box}]"""
    out = []
    for j, b in enumerate(track):
        if b.width == 0 or b.height / b.width > lie:
            continue
        for a in track[:j]:
            if b.ms - a.ms > window_ms or a.width == 0:
                continue
            if a.height / a.width >= stand and b.box[1] - a.box[1] >= drop * a.height:
                out.append({"start_ms": a.ms, "end_ms": b.ms,
                            "box": [min(a.box[0], b.box[0]), min(a.box[1], b.box[1]),
                                    max(a.box[2], b.box[2]), max(a.box[3], b.box[3])]})
                break
    merged: list[dict] = []
    for f in out:  # 겹치는 후보는 하나로
        if merged and f["start_ms"] <= merged[-1]["end_ms"]:
            merged[-1]["end_ms"] = f["end_ms"]
        else:
            merged.append(f)
    return merged


def to_scenes(video: str, found: list[dict], note: str = "") -> list[dict]:
    """spans/falls 결과 → run_code result.json의 scenes 형식."""
    return [{"video": video, "start_ms": f["start_ms"], "end_ms": f["end_ms"], "box": f.get("box"),
             "track": None, "note": note or f"자세 {f.get('hits', '')}회".strip()} for f in found]
