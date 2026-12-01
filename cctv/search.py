"""프롬프트로 트랙을 찾는다.

1. 프롬프트 → {"targets": [COCO 클래스], "zones": [...], "question": "..."}
2. 움직인 트랙을 모두 후보로 두고 순서만 정한다(targets 클래스 먼저). 라벨로 거르지 않는다:
   YOLO가 잘못 분류한 트랙(예: dog로 잡힌 고양이)도 예산 안에서 멀티모달이 보게 한다.
3. 순서대로 예산만큼 점수를 매긴다: 격자 이미지 + question에 yes/no로 먼저 답하게 하고
   첫 토큰의 P(yes)를 p_match로 쓴다. yes로 답하면 같은 호출에서 이유 한 문장을 이어 받는다.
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


def query_schema(zones: list[str]) -> dict:
    zone_items = {"type": "string", "enum": zones} if zones else {"type": "string"}
    return {
        "type": "object",
        "properties": {
            "targets": {
                "type": "array",
                "items": {"type": "string", "enum": COCO_CLASSES},
                "minItems": 1,
            },
            "zones": {"type": "array", "items": zone_items, "maxItems": len(zones)},
            "question": {"type": "string"},
        },
        "required": ["targets", "zones", "question"],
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
    return {
        "targets": targets,
        "zones": [z for z in q.get("zones", []) if z in zones],
        "question": question,
    }


def parse_prompt(llm, prompt: str, zones: list[str] | None = None) -> dict:
    zones = zones or []
    system = PARSE_SYSTEM.format(
        classes=", ".join(COCO_CLASSES), zones=", ".join(zones) or "(none)"
    )
    q = llm.json(
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        query_schema(zones),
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


def _safe_judge(llm, grids: list[str], question: str, threshold: float) -> dict:
    try:
        return judge(llm, grids, question, threshold)
    except Exception as e:  # 한 트랙 실패로 검색 전체를 멈추지 않는다
        return {"p_match": None, "match": None, "reason": "", "error": f"{type(e).__name__}: {e}"}


def search(
    llm,
    prompt: str,
    tracks: list[Track],
    zones=None,
    workers: int = 8,
    budget: int = 300,
    threshold: float = 0.5,
    on_result: Callable[[dict], None] | None = None,
) -> dict:
    """budget: 점수를 매길 격자(창) 수(0이면 모두). 트랙의 창은 순서대로 이어서 본다.
    on_result: 트랙 하나의 판단이 끝날 때마다 부른다."""
    query = parse_prompt(llm, prompt, zones)
    cands = order_candidates(tracks, query["targets"])
    chosen: list[tuple[Track, list[str]]] = []
    used = 0
    for t in cands:
        gs = grids_of(t)
        if budget:
            gs = gs[: budget - used]
            if not gs:
                break
        chosen.append((t, gs))
        used += len(gs)
    left = cands[len(chosen) :]

    def run(item: tuple[Track, list[str]]) -> dict:
        t, gs = item
        r = {
            "track_id": t.id,
            "cls": t.cls,
            "group": t.group,
            "static": t.static,
            "light": t.light,
            "target": t.cls in query["targets"],
            "start_ms": t.start_ms,
            "end_ms": t.end_ms,
            "grid": gs[0],
            "n_windows": len(gs),
            **_safe_judge(llm, gs, query["question"], threshold),
        }
        if on_result:
            on_result(r)
        return r

    # 스레드 풀은 넣은 순서대로 꺼내므로 앞 순서의 후보부터 판단한다
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(run, chosen))
    # 점수 높은 순, 실패한 것은 맨 뒤
    results.sort(key=lambda r: (r["p_match"] is None, -(r["p_match"] or 0.0)))
    return {
        "prompt": prompt,
        "query": query,
        "model": llm.model,
        "budget": budget,
        "threshold": threshold,
        "candidates": len(cands),
        "judged_grids": used,
        "left": {
            "target": sum(t.cls in query["targets"] for t in left),
            "other": sum(t.cls not in query["targets"] for t in left),
        },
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
        if r.get("reason") or r.get("error"):
            lines += [f"> {r.get('error') or r['reason']}", ""]
        if r.get("grid"):
            lines += [f"![]({os.path.relpath(r['grid'], md.parent)})", ""]
    md.write_text("\n".join(lines))
    return md
