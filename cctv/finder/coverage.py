"""본 범위(coverage): "끝까지 확인"에서 어디까지 봤는지 층별로 센다.

층: GPU로 훑음 → 장면으로 잡힘 → 판단 LLM이 봄 → 사람에게 보여 줌.
- 범위와 기준은 계획 LLM이 set_scope로 정한다: 영상, 시간 구간, 훑기 방식(pose: 자세 훑기 / tracks: 준비
  단계의 YOLO 2fps 훑기), 다 판단해야 할 장면 묶음, 빈 구간 표본 수.
- 빈 구간 표본: 범위에서 잡힌 장면이 덮지 않은 시간 중 무작위로 고른 짧은 장면. 표본 n개를 다 봐서 하나도
  안 나왔으면, 그런 구간의 최대 1 - 0.05^(1/n)에는 있을 수 있다(95% 기준. 20개면 약 14%, 30개면 약 10%).
- 끝까지 확인에서 조건(missing)이 남아 있으면 코드가 finish(candidates / not_found)를 거절한다.
  status=stopped로는 언제든 끝낼 수 있고, 결과에 "여기까지만 봤다"는 범위가 함께 남는다.
- no 표본: 로컬 판단 모델(Qwen3.6)은 모름을 거의 쓰지 않아 "모름은 다시 본다"가 일하지 않는다. no를 버려도
  되는지 시험하기 전까지, 끝까지 확인을 끝낼 때 no로 답한 장면 중 무작위 표본을 사람에게 보여 준다(no_sample).
  사람이 직접 보고 판단하는 용도라 finish를 막지 않는다.
"""

import math
import random

from cctv.finder.photos import Scene
from cctv.finder.pose import load, pose_path, scanned, subtract, total, union

GAP_HALF_MS = 1000.0
GAP_DEFAULT = 20
SCENE_PAD_MS = 1000.0  # 잡힌 장면이 앞뒤로 이만큼 덮는다고 본다
NO_SAMPLE_RATE, NO_SAMPLE_MIN, NO_SAMPLE_MAX = 0.1, 5, 20
NO_SAMPLE_NOTE = "no 표본: 판단 모델이 no로 답한 장면 중 무작위로 고른 것. 직접 보고 판단한다"


def upper_95(n: int) -> float | None:
    """n개 표본에서 0건일 때 놓쳤을 수 있는 비율의 95% 상한."""
    return None if n <= 0 else round(1 - 0.05 ** (1 / n), 3)


def video_range(scope: dict, duration_ms: float | None) -> tuple[float, float]:
    s = float(scope.get("start_ms") or 0.0)
    e = scope.get("end_ms")
    e = float(e) if e is not None else (duration_ms or s)
    if duration_ms:
        e = min(e, duration_ms)
    return s, max(s, e)


def scope_scene_ids(state: dict) -> list[str]:
    scope = state.get("scope") or {}
    sets = state.get("sets", {})
    ids = [i for name in scope.get("sets", []) for i in sets.get(name, [])]
    return list(dict.fromkeys(ids))


def coverage(state: dict, ws) -> dict:
    scope = state.get("scope")
    scenes, verdicts, shown = state.get("scenes", {}), state.get("verdicts", {}), state.get("shown", {})
    if not scope:
        return {"scope": None, "missing": ["set_scope로 범위와 '다 봤다'의 기준을 정하지 않았다"]}
    missing: list[str] = []
    ids = [i for i in scope_scene_ids(state) if i in scenes]
    gap_ids = [i for i in state.get("sets", {}).get("gaps", []) if i in scenes]
    per: dict = {}
    for v in scope["videos"]:
        try:
            _, dur = ws.probe(v)
        except OSError:
            per[v] = {"error": "전처리가 없어 볼 수 없다"}
            missing.append(f"{v}: 전처리가 없어 볼 수 없다(범위에서 빼거나 준비를 먼저 한다)")
            continue
        r = video_range(scope, dur)
        if scope.get("scan") == "pose":
            done = union([(max(a, r[0]), min(b, r[1])) for a, b in scanned(load(pose_path(v, ws.pose_dir)),
                                                                           scope.get("step_ms", 500))])
            left = subtract([r], done)
        else:
            has = (ws.cache / "sweep" / f"{v}.json").exists()
            left = [] if has else [r]
        mine = [Scene.from_dict(scenes[i]) for i in ids if scenes[i]["video"] == v]
        judged = [sc for sc in mine if sc.id in verdicts]
        per[v] = {"range_s": round((r[1] - r[0]) / 1000, 1), "scanned_s": round((total([r]) - total(left)) / 1000, 1),
                  "caught": len(mine), "caught_s": round(total([(sc.start_ms, sc.end_ms) for sc in mine]) / 1000, 1),
                  "judged": len(judged), "shown": sum(sc.id in shown for sc in mine)}
        if left:
            missing.append(f"{v}: 훑지 않은 구간 {total(left) / 1000:.0f}초({scope.get('scan')})")
    unjudged = [i for i in ids if i not in verdicts]
    if unjudged:
        missing.append(f"범위 묶음에서 아직 판단하지 않은 장면 {len(unjudged)}개")
    unsure = [i for i in ids if verdicts.get(i, {}).get("answer") == "unsure" and i not in shown]
    if unsure:
        missing.append(f"모름으로 남은 장면 {len(unsure)}개(간격을 줄이거나 크게 보거나 질문을 바꿔 다시 judge하거나, "
                       "show로 사람에게 보여 준다)")
    need = int(scope.get("gap_samples", GAP_DEFAULT))
    gj = [i for i in gap_ids if verdicts.get(i, {}).get("answer") in ("yes", "no")]  # 모름은 표본으로 세지 않는다
    gap_unsure = sum(verdicts.get(i, {}).get("answer") == "unsure" for i in gap_ids)
    hits = [i for i in gj if verdicts[i].get("answer") == "yes"]
    if len(gj) < need:
        missing.append(f"빈 구간 표본 판단 {len(gj)}/{need}개(예/아니오로 답한 것만 센다. sample_gaps → judge)")
    gaps = {"samples": len(gj), "hits": len(hits), "need": need, "unsure": gap_unsure}
    if gj and not hits:
        gaps["upper_95"] = upper_95(len(gj))
    out = {"scope": scope, "videos": per, "unjudged": len(unjudged), "unsure": len(unsure), "gaps": gaps,
           "missing": missing}
    if state.get("no_sample") is not None:  # 정보일 뿐 missing에 넣지 않는다
        out["no_sample"] = {"shown": len(state["no_sample"]), "no_total": len(_no_ids(state))}
    return out


def _no_ids(state: dict) -> list[str]:
    """no로 답한 장면: 범위 묶음과 빈 구간 표본(범위가 없으면 판단한 모든 장면)."""
    verdicts = state.get("verdicts", {})
    if state.get("scope"):
        ids = scope_scene_ids(state) + state.get("sets", {}).get("gaps", [])
    else:
        ids = list(verdicts)
    return [i for i in dict.fromkeys(ids) if verdicts.get(i, {}).get("answer") == "no"]


def no_sample(state: dict, seed: str) -> list[str]:
    """no로 답한 장면 중 10%(최소 5개, 최대 20개, no가 그보다 적으면 모두)를 무작위로. 같은 seed면 같다."""
    nos = _no_ids(state)
    n = min(len(nos), max(NO_SAMPLE_MIN, min(NO_SAMPLE_MAX, math.ceil(len(nos) * NO_SAMPLE_RATE))))
    picked = set(random.Random(seed).sample(nos, n))
    return [i for i in nos if i in picked]


def sample_gaps(state: dict, ws, n: int, seed: str) -> list[Scene]:
    """범위 안에서 잡힌 장면이 덮지 않은 시간 중 무작위로 n개(길이에 비례해 영상을 고른다)."""
    scope = state.get("scope")
    if not scope:
        raise ValueError("set_scope를 먼저 부른다")
    scenes = state.get("scenes", {})
    taken = [Scene.from_dict(scenes[i]) for i in scope_scene_ids(state) if i in scenes]
    pools: list[tuple[str, float, float]] = []
    durs: dict[str, float | None] = {}
    for v in scope["videos"]:
        try:
            _, durs[v] = ws.probe(v)
        except OSError:
            continue
        r = video_range(scope, durs[v])
        cover = [(sc.start_ms - SCENE_PAD_MS, sc.end_ms + SCENE_PAD_MS) for sc in taken if sc.video == v]
        pools += [(v, s, e) for s, e in subtract([r], cover) if e - s >= 1.0]
    if not pools:
        return []
    rng = random.Random(seed)
    lens = [e - s for _, s, e in pools]
    out, seen = [], set()
    for _ in range(n * 3):
        if len(out) >= n:
            break
        v, s, e = rng.choices(pools, weights=lens)[0]
        t = round(rng.uniform(s, e))
        dur = durs[v]
        sc = Scene(v, max(0.0, t - GAP_HALF_MS), min(dur or t + GAP_HALF_MS, t + GAP_HALF_MS), source="gap",
                   note="빈 구간 표본")
        if sc.id not in seen:
            seen.add(sc.id)
            out.append(sc)
    return out
