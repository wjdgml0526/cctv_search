"""MEVA 정답 라벨과 우리 트랙·검색 결과를 비교한다(MEVA 시험 전용).

실행(프로젝트 폴더에서):
    uv run python -m scripts.meva_eval                       # 추적 단계 재현율
    uv run python -m scripts.meva_eval --search outputs/search/<결과>.json  # 판단 단계
    uv run python -m scripts.meva_eval --tracks cache/candidates            # 병렬 2단계 캐시

정답 행동의 등장 물체(사람, 가방 등)와 우리 트랙이 행동 구간 안에서
IoU 0.3 이상인 시점이 3번 이상(구간 안 박스가 3개보다 적으면 그 박스 모두) 있으면
그 행동에 "해당하는 트랙"으로 본다.
"""

import argparse
import ast
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from cctv.track import Track, load_tracks

MEVA_FPS = 30.0
IOU_MIN = 0.3
HITS_MIN = 3

# 우리 트랙 클래스(COCO) → 맞춰 볼 MEVA 물체 종류
TRACK_TO_MEVA = {
    "person": {"person"},
    "suitcase": {"bag", "other"},
    "backpack": {"bag", "other"},
    "handbag": {"bag", "other"},
    "bicycle": {"bicycle"},
    "car": {"vehicle"},
    "truck": {"vehicle"},
    "bus": {"vehicle"},
}

# 실험 프롬프트 → 비교할 MEVA 행동(빈 집합이면 정답 없음, 대조군)
PROMPT_TO_ACTS = {
    "무거운 물건을 들고 가는 사람": {"person_carries_heavy_object"},
    "물건을 내려놓는 사람": {"person_puts_down_object"},
    "차에 짐을 싣거나 내리는 사람": {"person_loads_vehicle", "person_unloads_vehicle"},
    "자전거 타는 사람": {"person_rides_bicycle"},
    "빈손으로 걷는 사람": set(),
}
TARGET_ACTS = set().union(*PROMPT_TO_ACTS.values())
THRESHOLDS = (0.5, 0.7, 0.9, 0.97)

_GEOM = re.compile(r"'g0': '(\d+) (\d+) (\d+) (\d+)'.*'id1': (\d+).*'ts0': (\d+)")


@dataclass
class Actor:
    id1: int
    kind: str  # person, bag, other, bicycle, vehicle
    start_f: int
    end_f: int


@dataclass
class Activity:
    clip: str
    name: str
    id2: int
    actors: list[Actor]
    tracks: set[str] = field(default_factory=set)  # 해당하는 우리 트랙 id


def _flow_lines(path: Path):
    """MEVA yml은 한 줄에 파이썬 dict 표기 하나다(`- {...}`)."""
    for line in path.read_text().splitlines():
        if line.startswith("- {"):
            yield ast.literal_eval(line[2:])


def load_clip(ann_dir: Path, clip: str):
    kinds = {}
    for d in _flow_lines(ann_dir / f"{clip}.types.yml"):
        if "types" in d:
            kinds[d["types"]["id1"]] = next(iter(d["types"]["cset3"]))
    acts = []
    for d in _flow_lines(ann_dir / f"{clip}.activities.yml"):
        a = d.get("act")
        if not a:
            continue
        name = next(iter(a["act2"]))
        if name not in TARGET_ACTS:
            continue
        actors = []
        for x in a["actors"]:
            s, e = x["timespan"][0]["tsr0"]
            actors.append(Actor(x["id1"], kinds.get(x["id1"], "?"), s, e))
        acts.append(Activity(clip, name, a["id2"], actors))
    need = {x.id1 for a in acts for x in a.actors}
    boxes: dict[int, dict[int, tuple[int, int, int, int]]] = defaultdict(dict)
    with open(ann_dir / f"{clip}.geom.yml") as f:
        for line in f:
            m = _GEOM.search(line)
            if m and int(m[5]) in need:
                boxes[int(m[5])][int(m[6])] = tuple(int(m[i]) for i in range(1, 5))
    return acts, boxes


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def track_hits_actor(track: Track, actor: Actor, actor_boxes: dict) -> bool:
    if actor.kind not in TRACK_TO_MEVA.get(track.cls, set()):
        return False
    n = hits = 0
    for ms, *box in track.boxes:
        f = round(ms * MEVA_FPS / 1000)
        if actor.start_f <= f <= actor.end_f and f in actor_boxes:
            n += 1
            hits += iou(box, actor_boxes[f]) >= IOU_MIN
    # 0.5초짜리 행동은 구간 안 박스가 2~3개뿐이라, 그보다 많이 요구하지 않는다
    return n > 0 and hits >= min(HITS_MIN, n)


def average_precision(scored: list[tuple[float, bool]]) -> float:
    """점수 높은 순으로 줄 세웠을 때 양성마다 그 자리까지의 정밀도를 평균한다."""
    total = sum(pos for _, pos in scored)
    tp = acc = 0
    for i, (_, pos) in enumerate(sorted(scored, key=lambda x: -x[0]), 1):
        if pos:
            tp += 1
            acc += tp / i
    return acc / total if total else 0.0


def match_clip(acts: list[Activity], boxes: dict, tracks: list[Track]) -> None:
    for a in acts:
        for actor in a.actors:
            for t in tracks:
                if track_hits_actor(t, actor, boxes.get(actor.id1, {})):
                    a.tracks.add(t.id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meva", type=Path, default=Path("/hdd/data/meva"))
    ap.add_argument(
        "--tracks",
        type=Path,
        default=Path("cache/tracks"),
        help="cache/tracks(직렬, <영상>.json) 또는 cache/candidates(병렬 2단계, <영상>/tracks.json)",
    )
    ap.add_argument("--search", type=Path, nargs="*", default=[])
    args = ap.parse_args()

    ann_dir = args.meva / "annotations"
    all_acts: list[Activity] = []
    tracks_by_id: dict[str, Track] = {}
    for v in sorted((args.meva / "videos").glob("*.avi")):
        clip = v.name.split(".r13")[0]
        nested = args.tracks / clip / "tracks.json"
        tracks = load_tracks(nested if nested.exists() else args.tracks / f"{clip}.json")
        tracks_by_id.update({t.id: t for t in tracks})
        acts, boxes = load_clip(ann_dir, clip)
        match_clip(acts, boxes, tracks)
        all_acts.extend(acts)

    # 트랙 → 해당 행동 이름들
    track_acts: dict[str, set[str]] = defaultdict(set)
    for a in all_acts:
        for tid in a.tracks:
            track_acts[tid].add(a.name)

    print("== 추적 단계 재현율 (행동 하나에 해당 트랙이 있는 비율)")
    print(f"{'행동':32} {'정답':>4} {'아무 트랙':>8} {'움직인 사람':>10} {'격자 있는 트랙':>12}")
    for name in sorted(TARGET_ACTS):
        acts = [a for a in all_acts if a.name == name]
        any_t = sum(bool(a.tracks) for a in acts)
        person = sum(
            any(tracks_by_id[t].cls == "person" and tracks_by_id[t].moved for t in a.tracks)
            for a in acts
        )
        grid = sum(any(tracks_by_id[t].grid for t in a.tracks) for a in acts)
        n = len(acts) or 1
        print(f"{name:32} {len(acts):4d} {any_t / n:8.0%} {person / n:10.0%} {grid / n:12.0%}")

    out = Path("outputs/eval")
    out.mkdir(parents=True, exist_ok=True)
    name = "meva_track_acts.json" if args.tracks.name == "tracks" else f"meva_track_acts_{args.tracks.name}.json"
    (out / name).write_text(
        json.dumps({k: sorted(v) for k, v in track_acts.items()}, ensure_ascii=False, indent=1)
    )

    for path in args.search:
        res = json.loads(path.read_text())
        want = PROMPT_TO_ACTS.get(res["prompt"])
        judged = res["results"]
        pos = [r for r in judged if r["match"]]
        print(f"\n== 판단 단계: {res['prompt']} (모델 {res['model']})")
        err = sum(bool(r.get("error")) for r in judged)
        print(f"판단한 트랙 {len(judged)}개, match=true {len(pos)}개, error {err}개")
        if want is None:
            print("정답 대응이 없는 프롬프트")
            continue
        scored = [r for r in judged if r.get("p_match") is not None]
        if not want:
            print("대조군(정답 없음): match=true 수만 본다")
            for th in THRESHOLDS if scored else ():
                print(f"  p≥{th}: {sum(r['p_match'] >= th for r in scored)}개")
            continue
        true_ids = {r["track_id"] for r in pos}
        acts = [a for a in all_acts if a.name in want]
        found = sum(bool(a.tracks & true_ids) for a in acts)
        correct = sum(bool(track_acts.get(r["track_id"], set()) & want) for r in pos)
        print(f"재현율 {found}/{len(acts)} = {found / max(1, len(acts)):.0%}")
        print(f"정밀도 {correct}/{len(pos)} = {correct / max(1, len(pos)):.0%}")
        if not scored:
            continue
        is_pos = [bool(track_acts.get(r["track_id"], set()) & want) for r in scored]
        ap_ = average_precision([(r["p_match"], y) for r, y in zip(scored, is_pos)])
        print(f"트랙 AP {ap_:.3f} (양성 {sum(is_pos)}개, 무작위면 {sum(is_pos) / len(scored):.3f})")
        for th in THRESHOLDS:
            sel = [(r, y) for r, y in zip(scored, is_pos) if r["p_match"] >= th]
            ids = {r["track_id"] for r, _ in sel}
            rec = sum(bool(a.tracks & ids) for a in acts)
            prec = sum(y for _, y in sel)
            print(
                f"  p≥{th}: {len(sel)}개, 재현율 {rec / max(1, len(acts)):.0%}, "
                f"정밀도 {prec / max(1, len(sel)):.0%}"
            )


if __name__ == "__main__":
    main()
