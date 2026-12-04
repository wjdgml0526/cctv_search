"""프롬프트로 트랙을 찾는다.

1. 프롬프트 → {"targets": [COCO 클래스], "zones": [...], "question": "..."}
2. 움직인 트랙을 모두 후보로 두고 순서만 정한다(targets 클래스 먼저). 라벨로 거르지 않는다:
   YOLO가 잘못 분류한 트랙(예: dog로 잡힌 고양이)도 예산 안에서 멀티모달이 보게 한다.
3. 순서대로 예산만큼 점수를 매긴다: 격자 이미지 + question에 yes/no로 먼저 답하게 하고
   첫 토큰의 P(yes)를 p_match로 쓴다. yes로 답하면 같은 호출에서 이유 한 문장을 이어 받는다.
   judge_mode="attr"(OpenAI 등 logprobs가 없는 모델)이면 대상·조건마다 yes/no/unclear와
   0~100 점수를 JSON으로 받고 p_match = 점수/100으로 쓴다.
넓히기(widen): "if-none"이면 targets 클래스 후보만 먼저 판단하고, match가 하나도 없을 때만
나머지 클래스로 넘어간다. "never"는 targets만, "always"는 처음부터 모두(이전 방식).
구역(zone_files)을 주면 카메라마다 모델이 볼 구역을 고르고, 단계가
고른 구역·targets → 고른 구역·그 밖 클래스 → 오가는 길(targets → 그 밖) → 구역 밖(targets → 그 밖)이 된다.
"""

import json
import os
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from cctv.llm import image_part
from cctv.track import Track
from cctv.zones import choose_zones, track_zones, zone_tier

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]  # fmt: skip

PARSE_SYSTEM = (
    "You turn a user's search request about CCTV footage into a query.\n"
    "The footage was processed by an object detector with the COCO classes listed below, "
    "and each detected object was tracked. Tracks are inspected one at a time. Tracks of "
    'the classes you choose in "targets" are inspected first, but tracks of other classes '
    "may be inspected too, because the detector sometimes gives the wrong class.\n"
    "- targets: the COCO classes of the tracked object that the request is about. "
    "For actions done by people, choose person. If a class is easily confused with "
    "another (suitcase/backpack/handbag, car/truck/bus, cat/dog), include all of them.\n"
    "- zones: zone names mentioned in the request, chosen only from the zone list. "
    "Empty if none.\n"
    "- question: one yes/no question in Korean about ONE tracked object, which will be "
    "shown as a grid of crops of that object at several moments. Keep the request's own "
    "Korean words instead of rephrasing them. The object may be of any "
    "kind, so the question must ask both what the object is and the condition in the "
    "request (e.g. '무거운 물건을 들고 가는 사람인가?', not '사람이 무거운 물건을 들고 "
    "있는가?'). "
    "When the request names a kind of object that covers several classes, use a general "
    "word for it (e.g. 차량 for car/truck/bus, 가방 for suitcase/backpack/handbag).\n"
    "COCO classes: {classes}\nZones: {zones}"
)
PARSE_ATTR_EXTRA = (
    "\n- subject: what is searched for, as a short Korean noun (e.g. 사람, 차량, 고양이).\n"
    "- attributes: the conditions in the request about the subject, each a short Korean "
    "phrase keeping the request's own words (e.g. ['무거운 물건을 들고 간다'], "
    "['흰 모자를 썼다', '남색 배낭을 멨다', '파란 자전거를 탄다']). Leave out places "
    "(e.g. '쓰레기장 앞'): the crops do not show where the object is. Empty if the request "
    "names only the subject."
)
PARSE_ACTION_EXTRA = (
    "\n- action_s: how many seconds the action in the request usually takes, from its start to "
    "its end (a quick motion may take well under 1 second). Use 0 if the request is not about "
    "an action."
)

_GRID_INTRO = (
    "You review crops from a CCTV camera. "
    "The image is a grid of crops of ONE tracked object at different moments; "
    "the time is written at the top-left of each crop. "
)
# 이유를 먼저 쓰게 하면 답의 확률이 0이나 1로 몰려 점수로 쓸 수 없었다(2026-11-25 MEVA)
SCORE_SYSTEM = _GRID_INTRO + (
    "Answer the question about that object with yes or no first. "
    "If yes, continue with one sentence in Korean describing what you see that answers "
    "the question (e.g. 'yes. 사람이 상자를 들고 왼쪽으로 걸어간다.'). If no, write only no."
)


def query_schema(zones: list[str], attrs: bool = False, action: bool = False) -> dict:
    zone_items = {"type": "string", "enum": zones} if zones else {"type": "string"}
    props = {
        "targets": {
            "type": "array",
            "items": {"type": "string", "enum": COCO_CLASSES},
            "minItems": 1,
        },
        "zones": {"type": "array", "items": zone_items, "maxItems": len(zones)},
        "question": {"type": "string"},
    }
    if attrs:
        props["subject"] = {"type": "string"}
        props["attributes"] = {"type": "array", "items": {"type": "string"}}
    if action:
        props["action_s"] = {"type": "number"}
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def validate_query(q: dict, zones: list[str]) -> dict:
    """스키마를 벗어난 값이 와도 쓸 수 있는 것만 남긴다."""
    targets = [t for t in dict.fromkeys(q.get("targets", [])) if t in COCO_CLASSES]
    if not targets:
        raise ValueError(f"고를 수 있는 클래스가 없다: {q}")
    question = str(q.get("question", "")).strip()
    if not question:
        raise ValueError(f"질문이 비어 있다: {q}")
    out = {
        "targets": targets,
        "zones": [z for z in q.get("zones", []) if z in zones],
        "question": question,
    }
    if "subject" in q:
        out["subject"] = str(q["subject"]).strip() or "물체"
        out["attributes"] = [a.strip() for a in dict.fromkeys(q.get("attributes", [])) if a.strip()]
    if "action_s" in q:
        out["action_s"] = q["action_s"]
    return out


def parse_prompt(
    llm, prompt: str, zones: list[str] | None = None, attrs: bool = False, action: bool = False
) -> dict:
    zones = zones or []
    system = PARSE_SYSTEM.format(
        classes=", ".join(COCO_CLASSES), zones=", ".join(zones) or "(none)"
    ) + (PARSE_ATTR_EXTRA if attrs else "") + (PARSE_ACTION_EXTRA if action else "")
    q = llm.json(
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        query_schema(zones, attrs, action),
        max_tokens=1000,  # 추론 모델은 생각하는 토큰도 여기서 센다
    )
    return validate_query(q, zones)


def video_of(track_id: str) -> str:
    """트랙 id `<video_key>-<구간>-<추적기 번호>`에서 video_key."""
    return track_id.rsplit("-", 2)[0]


def grids_of(track: Track) -> list[str]:
    """판단할 격자들. 직렬 캐시(group 0)는 움직인 트랙의 격자 한 장뿐이다."""
    if track.grids:
        return track.grids
    return [track.grid] if track.grid and (track.moved or track.group) else []


def order_candidates(tracks: list[Track], targets: list[str]) -> list[Track]:
    """판단할 후보와 순서. 격자가 있는 트랙만 판단할 수 있다. 거르지 않고 순서만 정한다.

    순서: 묶음(① 둘 다 → ② YOLO만 → ③ 차분만) → 정지·빛 변화가 아닌 것 → targets 클래스
    → 영상마다 번갈아 → 시작 시각. 영상마다 번갈아 보는 것은 예산이 모자랄 때 뒤쪽 영상이
    통째로 빠지지 않게 하려는 것이다. 구역(ROI)은 나중에 정지 여부 다음에 넣는다.
    """
    cands = [t for t in tracks if grids_of(t)]

    def head(t: Track) -> tuple:
        return (t.group or 1, t.static or t.light, t.cls not in targets)

    rank: dict[str, int] = {}
    seen: dict[tuple, int] = {}
    for t in sorted(cands, key=lambda t: (*head(t), video_of(t.id), t.start_ms)):
        k = (*head(t), video_of(t.id))
        rank[t.id] = seen.get(k, 0)
        seen[k] = rank[t.id] + 1
    return sorted(cands, key=lambda t: (*head(t), rank[t.id], video_of(t.id), t.start_ms))

ATTR_SYSTEM = _GRID_INTRO + (
    "The user's request and the subject and conditions taken from it are given. "
    "For the subject and for each condition, answer yes, no, or unclear "
    "(unclear when the image quality or the view does not let you tell). "
    "score: 0 to 100, how likely this object is what the request is looking for. "
    "Unclear conditions lower the score but do not make it 0. "
    # 사진 칸 사이에 빠진 순간을 앞뒤 변화로 판단하게 한다. G506 출입구 정답이 0.1 → 0.9점,
    # 2026-12-02 표본 80장은 AP가 거의 같고 0.5점 이상 오답은 조금 줄었다(2026-12-04)
    "The crops are samples in time, so the exact moment of an action often falls between them. "
    "Judge like a person reviewing the footage: if earlier and later crops show a change that this "
    "object most likely caused (for example an item that was not there appears next to it, or an item "
    "it was holding is gone), treat the action as having happened and answer yes, and name the crops "
    "that show the change in the reason. Answer unclear only when the change is not visible or could "
    "easily have another cause. "
    "reason: one sentence in Korean about what you see. "
    "Reply in JSON with keys subject, attributes (a list of name and answer), score, reason."
)
ANSWERS = ["yes", "no", "unclear"]


def attr_schema(attributes: list[str]) -> dict:
    name = {"type": "string", "enum": attributes} if attributes else {"type": "string"}
    return {
        "type": "object",
        "properties": {
            "subject": {"type": "string", "enum": ANSWERS},
            "attributes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"name": name, "answer": {"type": "string", "enum": ANSWERS}},
                    "required": ["name", "answer"],
                    "additionalProperties": False,
                },
            },
            "score": {"type": "integer", "minimum": 0, "maximum": 100},
            "reason": {"type": "string"},
        },
        "required": ["subject", "attributes", "score", "reason"],
        "additionalProperties": False,
    }


def attr_text(prompt: str, query: dict) -> str:
    conds = "\n".join(f"- {a}" for a in query.get("attributes", [])) or "- (없음)"
    return f"요청: {prompt}\n대상: {query.get('subject', '물체')}\n조건:\n{conds}"


def attr_messages(prompt: str, query: dict, grid: str) -> list[dict]:
    return [
        {"role": "system", "content": ATTR_SYSTEM},
        {"role": "user", "content": [image_part(grid), {"type": "text", "text": attr_text(prompt, query)}]},
    ]


def attr_score(answer: dict) -> float:
    return max(0, min(100, int(answer.get("score", 0)))) / 100


def judge_attr(llm, grids: list[str], prompt: str, query: dict, threshold: float) -> dict:
    """창(격자)마다 대상·조건 답과 점수를 받는다. 트랙 점수는 최댓값, 답·이유는 그 창의 것."""
    scores, best = [], None
    for i, g in enumerate(grids):
        a = llm.json(
            attr_messages(prompt, query, g), attr_schema(query.get("attributes", [])), max_tokens=1000
        )
        p = attr_score(a)
        scores.append(p)
        if best is None or p > best[0]:
            best = (p, a, i)
    p, a, i = best
    return {
        "p_match": p,
        "match": p >= threshold,
        "reason": str(a.get("reason", "")).strip(),
        "subject": a.get("subject"),
        "attributes": a.get("attributes", []),
        "grid": grids[i],
        "window": i,
        "window_p": scores,
    }


def _messages(system: str, grid: str, question: str) -> list[dict]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": [image_part(grid), {"type": "text", "text": question}]},
    ]


def judge(llm, grids: list[str], question: str, threshold: float) -> dict:
    """창(격자)마다 점수를 매기고, 트랙 점수는 그 최댓값이다. 이유·격자는 최고 점수 창의 것.

    이유는 모델이 yes로 답했을 때만 있다. 기준값과는 따로라, match가 아니어도 이유가 있을 수 있다.
    """
    scores = []
    best = None
    for i, g in enumerate(grids):
        p, mass, reason = llm.yes_prob(_messages(SCORE_SYSTEM, g, question))
        scores.append(round(p, 4))
        if best is None or p > best[0]:
            best = (p, mass, reason, i)
    p, mass, reason, i = best
    return {
        "p_match": p,
        "match": p >= threshold,
        "yn_mass": mass,
        "reason": reason,
        "grid": grids[i],
        "window": i,
        "window_p": scores,
    }


def _safe_judge(llm, grids: list[str], question: str, threshold: float, attr=None) -> dict:
    """attr: (프롬프트, 질의)를 주면 대상·조건 판단(judge_attr), 없으면 yes/no 확률 판단."""
    try:
        if attr:
            return judge_attr(llm, grids, attr[0], attr[1], threshold)
        return judge(llm, grids, question, threshold)
    except Exception as e:  # 한 트랙 실패로 검색 전체를 멈추지 않는다
        return {"p_match": None, "match": None, "reason": "", "error": f"{type(e).__name__}: {e}"}


# 후보의 성격. 어느 것부터 볼지는 모델이 프롬프트를 보고 정한다(choose_kinds). 버리지 않고 순서만 바꾼다
KINDS = {
    "moving": "움직인 물체(검출기가 추적함)",
    "motion": "움직임만 잡힘. 검출기가 물체로 못 잡은 것(작거나 어둡거나 빠름)",
    "still": "제자리에 있는 물체. 사람이 서 있는 것도 포함",
    "parked_near_motion": "주차된 차처럼 계속 서 있는 물체인데, 그 자리에서 움직임이 있었음",
    "parked": "계속 서 있는 물체. 주변 움직임 없음",
    "light": "빛이 바뀐 자리(헤드라이트, 깜빡이, 센서등)",
}
KIND_SYSTEM = (
    "You plan a search over candidates from CCTV footage. Candidates are grouped by kind "
    "(kind: description). Given the user's request, order ALL kinds from the most to the "
    "least likely to contain what the request looks for. Candidates are judged in this order. "
    "reason: one sentence in Korean. Reply in JSON with keys order, reason."
)


def kind_of(t: Track) -> str:
    if t.light:
        return "light"
    if t.group == 3:
        return "motion"
    if t.static:
        return "parked_near_motion" if t.group == 1 else "parked"
    return "moving" if t.moved else "still"


def choose_kinds(llm, prompt: str, counts: dict[str, int]) -> dict:
    """먼저 볼 종류의 순서. 모델이 빠뜨린 종류는 뒤에 붙여 아무것도 버리지 않는다."""
    listing = "\n".join(f"- {k}: {d} ({counts.get(k, 0)}장)" for k, d in KINDS.items())
    schema = {
        "type": "object",
        "properties": {
            "order": {"type": "array", "items": {"type": "string", "enum": list(KINDS)}},
            "reason": {"type": "string"},
        },
        "required": ["order", "reason"],
        "additionalProperties": False,
    }
    msgs = [
        {"role": "system", "content": KIND_SYSTEM},
        {"role": "user", "content": f"종류:\n{listing}\n\n요청: {prompt}"},
    ]
    a = llm.json(msgs, schema, max_tokens=1000)
    order = [k for k in dict.fromkeys(a.get("order", [])) if k in KINDS]
    order += [k for k in KINDS if k not in order]
    return {"order": order, "reason": str(a.get("reason", "")).strip()}


def plan_items(
    tracks: list[Track], query: dict, kinds: list[str], zones: dict, zone_files: dict, camera_of: dict,
    grids=grids_of,
) -> list[list]:
    """볼 순서대로 [트랙 id, 격자, 단계]. 단계 = (구역, 대상인지), 단계 안에서는 종류 순서.
    구역은 고른 구역 → 오가는 길 → 구역 밖. grids: 트랙 → 격자 경로들."""
    tier = {}
    for t in tracks:
        cam = camera_of.get(video_of(t.id))
        tier[t.id] = zone_tier(t.boxes, zone_files[cam], zones[cam]) if cam in zone_files else 1
    cands = order_candidates(tracks, query["targets"])
    cands.sort(
        key=lambda t: (tier[t.id], t.cls not in query["targets"], kinds.index(kind_of(t)))
    )  # 안정 정렬이라 같은 자리에서는 기존 순서를 지킨다
    return [
        [t.id, g, tier[t.id] * 2 + (t.cls not in query["targets"])] for t in cands for g in grids(t)
    ]


def _take(cands: list[Track], room: int | None) -> tuple[list[tuple[Track, list[str]]], int]:
    """순서대로 격자를 room장까지 고른다(None이면 모두). [(트랙, 격자들)]과 쓴 장 수."""
    chosen, used = [], 0
    for t in cands:
        gs = grids_of(t)
        if room is not None:
            gs = gs[: room - used]
            if not gs:
                break
        chosen.append((t, gs))
        used += len(gs)
    return chosen, used


def search(
    llm,
    prompt: str,
    tracks: list[Track],
    zones=None,
    workers: int = 8,
    budget: int = 300,
    threshold: float = 0.5,
    on_result: Callable[[dict], None] | None = None,
    widen: str = "if-none",
    judge_mode: str = "yesno",
    zone_files: dict[str, dict] | None = None,
    camera_of: dict[str, str] | None = None,
) -> dict:
    """budget: 점수를 매길 격자(창) 수(0이면 모두). 트랙의 창은 순서대로 이어서 본다.
    widen: "if-none"(targets 먼저, match가 없을 때만 나머지) / "never"(targets만) / "always"(모두).
    judge_mode: "yesno"(첫 토큰 확률) / "attr"(대상·조건 답과 0~100 점수, logprobs 없는 모델용).
    zone_files: 카메라 → 구역 파일, camera_of: 영상(video_key) → 카메라. 구역 파일이 없는
    카메라의 트랙과 모델이 "전부"를 고른 카메라의 트랙은 구역 안으로 본다.
    on_result: 트랙 하나의 판단이 끝날 때마다 부른다."""
    if widen not in ("if-none", "never", "always"):
        raise ValueError(f"widen: {widen}")
    attr_mode = judge_mode == "attr"
    usage0 = dict(getattr(llm, "usage", {}))
    query = parse_prompt(llm, prompt, zones, attrs=attr_mode)
    cands = order_candidates(tracks, query["targets"])
    zone_files, camera_of = zone_files or {}, camera_of or {}
    chosen_zones = {cam: choose_zones(llm, prompt, zf) for cam, zf in zone_files.items()}
    track_zone: dict[str, list[str]] = {}
    in_zone: dict[str, bool] = {}
    on_path: dict[str, bool] = {}
    for t in cands:
        cam = camera_of.get(video_of(t.id))
        if cam not in zone_files:
            in_zone[t.id] = True
            continue
        zs = track_zones(t.boxes, zone_files[cam])
        track_zone[t.id] = sorted(zs)
        in_zone[t.id] = chosen_zones[cam]["all"] or bool(zs & set(chosen_zones[cam]["zones"]))
        on_path[t.id] = not in_zone[t.id] and bool(zs & set(chosen_zones[cam]["path"]))

    def is_target(t: Track) -> bool:
        return t.cls in query["targets"]

    if widen == "always":
        stages = [cands]
    else:
        stages = [
            [t for t in cands if in_zone[t.id] and is_target(t)],
            [t for t in cands if in_zone[t.id] and not is_target(t)],
            [t for t in cands if on_path.get(t.id) and is_target(t)],
            [t for t in cands if on_path.get(t.id) and not is_target(t)],
            [t for t in cands if not in_zone[t.id] and not on_path.get(t.id) and is_target(t)],
            [t for t in cands if not in_zone[t.id] and not on_path.get(t.id) and not is_target(t)],
        ]
        if widen == "never":
            stages = stages[:1]
        elif not zone_files:  # 구역이 없으면 targets → 그 밖 두 단계(이전과 같다)
            stages = [stages[0], stages[1]]

    def run(item: tuple[Track, list[str]], stage: int) -> dict:
        t, gs = item
        r = {
            "track_id": t.id,
            "cls": t.cls,
            "group": t.group,
            "static": t.static,
            "light": t.light,
            "target": t.cls in query["targets"],
            "stage": stage,
            "zones": track_zone.get(t.id),
            "in_zone": in_zone[t.id],
            "start_ms": t.start_ms,
            "end_ms": t.end_ms,
            "grid": gs[0],
            "n_windows": len(gs),
            **_safe_judge(llm, gs, query["question"], threshold, (prompt, query) if attr_mode else None),
        }
        if on_result:
            on_result(r)
        return r

    results: list[dict] = []
    judged: set[str] = set()
    used = 0
    for i, stage in enumerate(stages, 1):
        if not stage:
            continue
        if results and any(r["match"] for r in results):
            break  # 앞 단계에서 찾았으면 넓히지 않는다
        room = budget - used if budget else None
        if room is not None and room <= 0:
            break
        chosen, n = _take(stage, room)
        used += n
        judged |= {t.id for t, _ in chosen}
        # 스레드 풀은 넣은 순서대로 꺼내므로 앞 순서의 후보부터 판단한다
        with ThreadPoolExecutor(workers) as ex:
            results += list(ex.map(lambda it, st=i: run(it, st), chosen))
    left = [t for t in cands if t.id not in judged]
    # 점수 높은 순, 실패한 것은 맨 뒤
    results.sort(key=lambda r: (r["p_match"] is None, -(r["p_match"] or 0.0)))
    return {
        "prompt": prompt,
        "query": query,
        "model": llm.model,
        "judge_mode": judge_mode,
        "widen": widen,
        "zones_chosen": chosen_zones,
        "stages": max((r["stage"] for r in results), default=0),
        "budget": budget,
        "threshold": threshold,
        "candidates": len(cands),
        "judged_grids": used,
        "left": {
            "target": sum(t.cls in query["targets"] for t in left),
            "other": sum(t.cls not in query["targets"] for t in left),
        },
        "usage": llm.usage_since(usage0) if hasattr(llm, "usage_since") else None,
        "results": results,
    }


def result_path(prompt: str, out_dir: Path = Path("outputs/search")) -> Path:
    """결과 파일 경로 `<시각>_<프롬프트>.json`. 진행 기록은 같은 이름의 .jsonl에 둔다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w가-힣]+", "_", prompt).strip("_")[:40]
    return out_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{slug}.json"


def save_result(result: dict, path: Path | None = None) -> Path:
    path = path or result_path(result["prompt"])
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return path


def save_markdown(result: dict, json_path: Path, top: int = 30) -> Path:
    """결과 JSON 옆에 같은 이름의 .md를 만든다. 점수 상위 top개를 격자 이미지와 함께 보여 준다.
    VSCode 마크다운 미리보기(Ctrl+Shift+V)로 본다."""
    md = json_path.with_suffix(".md")
    q = result["query"]
    rs = result["results"]
    n_match = sum(bool(r["match"]) for r in rs)
    lines = [
        f"# {result['prompt']}",
        "",
        f"- question: {q['question']}",
        f"- targets: {', '.join(q['targets'])}",
        *(
            [f"- 대상: {q['subject']}, 조건: {' / '.join(q['attributes']) or '없음'}"]
            if "subject" in q
            else []
        ),
        (
            f"- 모델 {result['model']}, 후보 {result['candidates']}개 중 {len(rs)}개 판단, "
            f"match(p≥{result['threshold']}) {n_match}개"
        ),
        f"- 점수 상위 {min(top, len(rs))}개",
        "",
    ]
    for i, r in enumerate(rs[:top], 1):
        p = "error" if r["p_match"] is None else f"{r['p_match']:.3f}"
        s, e = int(r["start_ms"] // 1000), int(r["end_ms"] // 1000)
        lines += [
            f"## {i}. p={p} · {r['cls']} · {s // 60:02d}:{s % 60:02d}~{e // 60:02d}:{e % 60:02d}",
            "",
            f"`{r['track_id']}`" + (" **match**" if r["match"] else ""),
            "",
        ]
        if r.get("attributes") is not None and r.get("subject") is not None:
            answers = [f"대상 {r['subject']}"] + [f"{a['name']} {a['answer']}" for a in r["attributes"]]
            lines += ["- " + " · ".join(answers), ""]
        if r.get("reason") or r.get("error"):
            lines += [f"> {r.get('error') or r['reason']}", ""]
        if r.get("grid"):
            lines += [f"![]({os.path.relpath(r['grid'], md.parent)})", ""]
    md.write_text("\n".join(lines))
    return md
