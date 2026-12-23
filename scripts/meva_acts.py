"""MEVA 행동 라벨을 우리 트랙과 맞춰 읽는다(시험 스크립트 eval_prejudge, eval_video_embed가 같이 쓴다).

meva_eval.load_clip은 정해 둔 행동만 읽어서, 행동 이름을 골라 읽는 판을 따로 둔다.
행동마다 맞는 우리 트랙(사람)과 정답 구간(프레임)을 돌려준다.
"""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from cctv.track import Track, load_tracks
from scripts.meva_eval import _GEOM, MEVA_FPS, Actor, _flow_lines, track_hits_actor

MEVA = Path("/hdd/data/meva")
TRACKS = Path("cache/candidates")


@dataclass
class Act:
    clip: str
    name: str
    start_ms: float  # 사람 등장 물체의 구간(없으면 행동 전체)
    end_ms: float
    tracks: set[str]  # 맞는 우리 사람 트랙


def clips(meva: Path = MEVA) -> list[str]:
    return sorted(v.name.split(".r13")[0] for v in (meva / "videos").glob("*.avi"))


def person_tracks(clip: str, tracks_dir: Path = TRACKS) -> list[Track]:
    return [t for t in load_tracks(tracks_dir / clip / "tracks.json") if t.cls == "person" and t.boxes]


def load_acts(clip: str, names: set[str] | None = None, meva: Path = MEVA,
              tracks_dir: Path = TRACKS) -> list[Act]:
    """names가 None이면 모든 행동. 사람 트랙이 하나도 안 맞는 행동도 tracks를 비워 돌려준다."""
    ann = meva / "annotations"
    kinds = {}
    for d in _flow_lines(ann / f"{clip}.types.yml"):
        if "types" in d:
            kinds[d["types"]["id1"]] = next(iter(d["types"]["cset3"]))
    raw = []
    for d in _flow_lines(ann / f"{clip}.activities.yml"):
        a = d.get("act")
        if not a:
            continue
        name = next(iter(a["act2"]))
        if names is not None and name not in names:
            continue
        s, e = a["timespan"][0]["tsr0"]
        actors = []
        for x in a["actors"]:
            xs, xe = x["timespan"][0]["tsr0"]
            actors.append(Actor(x["id1"], kinds.get(x["id1"], "?"), xs, xe))
        raw.append((name, s, e, actors))
    need = {x.id1 for _, _, _, xs in raw for x in xs}
    boxes: dict[int, dict] = defaultdict(dict)
    with open(ann / f"{clip}.geom.yml") as f:
        for line in f:
            m = _GEOM.search(line)
            if m and int(m[5]) in need:
                boxes[int(m[5])][int(m[6])] = tuple(int(m[i]) for i in range(1, 5))
    tracks = person_tracks(clip, tracks_dir)
    out = []
    for name, s, e, actors in raw:
        people = [x for x in actors if x.kind == "person"]
        if people:
            s, e = min(x.start_f for x in people), max(x.end_f for x in people)
        hit = {t.id for x in people for t in tracks if track_hits_actor(t, x, boxes.get(x.id1, {}))}
        out.append(Act(clip, name, s * 1000 / MEVA_FPS, e * 1000 / MEVA_FPS, hit))
    return out
