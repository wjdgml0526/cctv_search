"""에이전트가 부르는, 후보를 찾는 툴. 이미 만든 캐시만 조회해서 돈이 들지 않는다.

후보 하나는 사진 한 장(트랙 id, 그 트랙의 몇 번째 사진)이다. sheets=True면 원본 크기로 채운 사진(sheet.py),
아니면 미리 만든 격자(예전 검색을 이어 할 때)다. 툴은 장수와 번호만 돌려주고,
번호가 가리키는 후보는 부른 툴과 인자(defs)로 다시 구할 수 있어 중간에 꺼져도 이어진다.
"""

from bisect import bisect_left
from collections import Counter
from pathlib import Path

from cctv import sheet
from cctv.action import ActionGrids, Spacing
from cctv.search import COCO_CLASSES, grids_of, order_candidates, video_of
from cctv.sweep import load_sweep
from cctv.track import Track
from cctv.zones import zone_tier

NEAR_EXPAND = 1.2  # 박스를 이만큼 넓혀 겹치면 "옆"
NEAR_MS = 600.0  # 훑기(0.5초 간격)에서 시각이 이보다 먼 검출은 보지 않는다
DENSE = Spacing(0.2)  # 예전 격자 검색에서 애매한 장면을 다시 볼 간격
Photo = tuple[str, int]


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    params = {"type": "object", "properties": props, "required": required, "additionalProperties": False}
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


_STRS = {"type": "array", "items": {"type": "string"}}
_CLASSES = {"type": "array", "items": {"type": "string", "enum": COCO_CLASSES}}
TOOLS = [
    _fn(
        "find_objects",
        "Find objects the detector (YOLO, COCO classes) saw. near: keep only photos where the object "
        "touches a detected object of these classes. moving: whether the object's track moved.",
        {"classes": _CLASSES, "near": _CLASSES, "moving": {"type": "string", "enum": ["moving", "still", "any"]}},
        ["classes"],
    ),
    _fn(
        "find_motion",
        "Find background-difference candidates, including things the detector missed. "
        "motion: real movement. light: only brightness changed. any: both.",
        {"kind": {"type": "string", "enum": ["motion", "light", "any"]}},
        ["kind"],
    ),
    _fn(
        "find_in_zone",
        "Keep only the candidates in the zones the request is about. main: where the event itself "
        "happens. path: only the zones used to get there and leave. The zones are chosen for you.",
        {"candidates": {"type": "string"}, "part": {"type": "string", "enum": ["main", "path"]}},
        ["candidates", "part"],
    ),
    _fn(
        "judge",
        "Send the photos of these candidates (ids are merged) to the paid vision model. Photos already "
        "sent are skipped. subject: what is searched for, a short Korean noun. attributes: the conditions "
        "in the request about the subject, short Korean phrases keeping the request's own words; leave "
        "out places. subject and attributes of the first judge call are used for the whole search.",
        {"candidates": _STRS, "subject": {"type": "string"}, "attributes": _STRS, "reason": {"type": "string"}},
        ["candidates", "subject", "attributes", "reason"],
    ),
    _fn(
        "ask_user",
        "Ask the user a question in Korean with at least two options when something essential is unclear.",
        {"question": {"type": "string"}, "options": _STRS},
        ["question", "options"],
    ),
]


class Finder:
    """defs: 후보 번호 → {"tool", "args"}. zones: 카메라 → 정해진 구역(choose_zones·confirm_zones 결과)."""

    def __init__(self, tracks: list[Track], zone_files=None, camera_of=None, sweep_dir=Path("cache/sweep"), sheets=False):
        """sheets: 원본 크기 사진을 쓴다. 후보는 예전처럼 격자가 있는 트랙이다."""
        self.tracks = {t.id: t for t in tracks if grids_of(t)}
        self.sheets = sheets
        self._new: dict[str, sheet.Sheet] = {}  # 경로 → 원본 크기 사진(처음 볼 것과 다시 볼 것)
        self._old = ActionGrids([], DENSE)  # 예전 방식의 다시 볼 격자
        self._paths: dict[str, list[tuple[str, tuple[float, float] | None]]] = {}  # 트랙 → [(경로, 시간)]
        for t in self.tracks.values():
            if sheets:
                ss = sheet.plan_track(t)
                self._new |= {s.path: s for s in ss}
                self._paths[t.id] = [(s.path, s.span) for s in ss]
            else:
                gs = grids_of(t)
                self._paths[t.id] = [(g, tuple(t.windows[k]) if k < len(t.windows) else None) for k, g in enumerate(gs)]
        self.photos: set[Photo] = {(tid, i) for tid, ps in self._paths.items() for i in range(len(ps))}
        self.zone_files, self.camera_of, self.sweep_dir = zone_files or {}, camera_of or {}, sweep_dir
        self._sweep: dict[str, tuple[list[float], list]] = {}

    def grid(self, p: Photo) -> str:
        return self._paths[p[0]][p[1]][0]

    def span(self, p: Photo) -> tuple[float, float] | None:
        """사진이 담는 시간(ms). 예전 직렬 캐시의 격자는 None."""
        return self._paths[p[0]][p[1]][1]

    def span_of(self, tid: str, path: str) -> tuple[float, float] | None:
        return next((w for g, w in self._paths.get(tid, []) if g == path), None)

    def dense(self, tid: str, a: float, b: float) -> list[str]:
        """시간 [a, b]를 0.2초 간격으로 다시 볼 사진 경로들. 아직 만들지는 않는다."""
        t = self.tracks[tid]
        if self.sheets:
            ss = sheet.plan_span(t, a, b)
            self._new |= {s.path: s for s in ss}
            return [s.path for s in ss]
        ag = ActionGrids.for_spans([(t, a, b)], DENSE)
        self._old.by_path |= ag.by_path
        return list(ag.by_path)

    def prepare(self, paths: list[str], on_error=None) -> None:
        """보낼 사진 중 없는 것을 영상마다 만든다. on_error(영상, 오류)를 주면 그 영상만 건너뛴다."""
        by: dict[str, list[str]] = {}
        for p in paths:
            if not Path(p).exists() and (p in self._new or p in self._old.by_path):
                tid = self._new[p].track if p in self._new else self._old.by_path[p][0].id
                by.setdefault(video_of(tid), []).append(p)
        for video, ps in by.items():
            try:
                sheet.make(video, [self._new[p] for p in ps if p in self._new])
                self._old.prepare([p for p in ps if p in self._old.by_path])
            except (OSError, KeyError, ValueError, RuntimeError) as e:
                if on_error is None:
                    raise
                on_error(video, e)

    def ordered(self, photos: set[Photo]) -> list[Photo]:
        by: dict[str, list[int]] = {}
        for tid, i in sorted(photos):  # 집합 순서는 실행마다 달라서, 다른 기준이 같으면 트랙 id 순으로 둔다
            by.setdefault(tid, []).append(i)
        return [(t.id, i) for t in order_candidates([self.tracks[k] for k in by], []) for i in sorted(by[t.id])]

    def summary(self) -> str:
        cl = Counter(self.tracks[tid].cls or "(detector missed)" for tid, _ in self.photos)
        zones = "\n".join(
            f"- {cam}: {', '.join(z['name'] for z in zf['zones'])}" for cam, zf in self.zone_files.items()
        )
        return (
            f"{len({video_of(t) for t in self.tracks})} videos, {len(self.photos)} photos.\n"
            f"Photos by class: {dict(cl.most_common(20))}\nZones per camera:\n{zones or '(none)'}"
        )

    def cameras(self, photos: set[Photo]) -> list[str]:
        """구역을 정해야 하는 카메라들."""
        cams = {self.camera_of.get(video_of(tid)) for tid, _ in photos}
        return sorted(c for c in cams if c in self.zone_files)

    def resolve(self, cid: str, defs: dict, zones: dict) -> set[Photo]:
        if cid not in defs:
            raise ValueError(f"없는 후보 번호: {cid}")
        return self.find(defs[cid]["tool"], defs[cid]["args"], defs, zones)

    def find(self, tool: str, args: dict, defs: dict, zones: dict) -> set[Photo]:
        if tool == "find_objects":
            return self._objects(args["classes"], args.get("near") or [], args.get("moving") or "any")
        if tool == "find_motion":
            kind = args["kind"]
            if kind not in ("motion", "light", "any"):
                raise ValueError(f"kind: {kind}")
            ts = self.tracks
            return {
                p for p in self.photos
                if ts[p[0]].group == 3 and (kind == "any" or ts[p[0]].light == (kind == "light"))
            }
        if tool == "find_in_zone":
            if not self.zone_files:
                raise ValueError("이 검색에는 구역이 없다")
            if args["part"] not in ("main", "path"):
                raise ValueError(f"part: {args['part']}")
            base = self.resolve(args["candidates"], defs, zones)
            keep = {tid: self._in_part(self.tracks[tid], args["part"], zones) for tid in {t for t, _ in base}}
            return {p for p in base if keep[p[0]]}
        raise ValueError(f"없는 툴: {tool}")

    def _in_part(self, t: Track, part: str, zones: dict) -> bool:
        cam = self.camera_of.get(video_of(t.id))
        if cam not in self.zone_files:  # 구역 파일이 없는 카메라는 구역 안으로 본다
            return part == "main"
        tier = zone_tier(t.boxes, self.zone_files[cam], zones[cam])
        return tier <= 1 if part == "main" else tier == 2

    def _objects(self, classes: list[str], near: list[str], moving: str) -> set[Photo]:
        unknown = [c for c in [*classes, *near] if c not in COCO_CLASSES]
        if unknown:
            raise ValueError(f"없는 클래스: {unknown}")
        out = {p for p in self.photos if self.tracks[p[0]].cls in classes}
        if moving in ("moving", "still"):
            out = {p for p in out if self.tracks[p[0]].moved == (moving == "moving")}
        return {p for p in out if self._near(p, set(near))} if near else out

    def near(self, p: Photo, classes: set[str]) -> bool:
        """사진이 담는 시간 안에 이 클래스의 다른 물체가 옆에 잡혔는가(정렬 검색의 near 조건)."""
        return self._near(p, classes)

    def _near(self, p: Photo, classes: set[str]) -> bool:
        t = self.tracks[p[0]]
        s, e = self.span(p) or (t.start_ms, t.end_ms)
        times, dets = self._samples(video_of(t.id))
        for ms, x1, y1, x2, y2 in t.boxes:
            if not s <= ms <= e:
                continue
            dx, dy = (x2 - x1) * (NEAR_EXPAND - 1) / 2, (y2 - y1) * (NEAR_EXPAND - 1) / 2
            k = bisect_left(times, ms)
            for j in (k - 1, k):
                if not 0 <= j < len(times) or abs(times[j] - ms) > NEAR_MS:
                    continue
                for d in dets[j]:
                    if d[0] not in classes:
                        continue
                    same = d[0] == t.cls and max(abs(d[2] - x1), abs(d[3] - y1), abs(d[4] - x2), abs(d[5] - y2)) < 8
                    if not same and min(x2 + dx, d[4]) > max(x1 - dx, d[2]) and min(y2 + dy, d[5]) > max(y1 - dy, d[3]):
                        return True
        return False

    def _samples(self, video: str) -> tuple[list[float], list]:
        if video not in self._sweep:
            rows = load_sweep(self.sweep_dir / f"{video}.json")
            self._sweep[video] = ([ms for ms, _ in rows], [d for _, d in rows])
        return self._sweep[video]
