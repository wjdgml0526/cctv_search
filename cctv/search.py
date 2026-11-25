"""프롬프트로 트랙을 찾는다.

1. 프롬프트 → {"targets": [COCO 클래스], "zones": [...], "question": "..."}
2. 움직인 트랙 중 targets 클래스만 고른다(zones 필터는 구역을 그린 뒤에 붙인다)
3. 트랙마다 격자 이미지 + question → {"match", "confidence", "reason"}
"""

import json
import re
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
    "and each detected object was tracked. Only tracks of the classes you choose in "
    '"targets" will be inspected, one track at a time.\n'
    "- targets: the COCO classes of the tracked object that the request is about. "
    "For actions done by people, choose person. If a class is easily confused with "
    "another (suitcase/backpack/handbag, car/truck/bus), include all of them.\n"
    "- zones: zone names mentioned in the request, chosen only from the zone list. "
    "Empty if none.\n"
    "- question: one yes/no question in English about ONE tracked object, which will be "
    "shown as a grid of crops of that object at several moments. "
    "When the request names a kind of object that covers several classes, use a general "
    "word for it (e.g. vehicle for car/truck/bus, bag for suitcase/backpack/handbag).\n"
    "COCO classes: {classes}\nZones: {zones}"
)

JUDGE_SYSTEM = (
    "You review crops from a CCTV camera. "
    "The image is a grid of crops of ONE tracked object at different moments; "
    "the time is written at the top-left of each crop. "
    "Answer the question about that object. "
    "confidence is how sure you are that your match value is correct (0.0-1.0). "
    # 키 순서 = 스키마 순서. 이유를 먼저 쓰고 판단하게 한다
    "Reply in JSON with keys reason (one sentence), match, confidence."
)

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "match": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["reason", "match", "confidence"],
    "additionalProperties": False,
}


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


def select_tracks(tracks: list[Track], targets: list[str]) -> list[Track]:
    return [t for t in tracks if t.moved and t.grid and t.cls in targets]


def judge(llm, track: Track, question: str) -> dict:
    msgs = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": [image_part(track.grid), {"type": "text", "text": question}]},
    ]
    r = llm.json(msgs, JUDGE_SCHEMA)
    return {
        "match": bool(r["match"]),
        "confidence": float(r["confidence"]),
        "reason": str(r["reason"]),
    }


def _safe_judge(llm, track: Track, question: str) -> dict:
    try:
        return judge(llm, track, question)
    except Exception as e:  # 한 트랙 실패로 검색 전체를 멈추지 않는다
        return {"match": None, "confidence": None, "reason": "", "error": f"{type(e).__name__}: {e}"}


def search(llm, prompt: str, tracks: list[Track], zones=None, workers: int = 8) -> dict:
    query = parse_prompt(llm, prompt, zones)
    chosen = select_tracks(tracks, query["targets"])
    with ThreadPoolExecutor(workers) as ex:
        answers = list(ex.map(lambda t: _safe_judge(llm, t, query["question"]), chosen))
    results = [
        {
            "track_id": t.id,
            "cls": t.cls,
            "start_ms": t.start_ms,
            "end_ms": t.end_ms,
            "grid": t.grid,
            **a,
        }
        for t, a in zip(chosen, answers)
    ]
    # 맞다는 것부터(확신도 높은 순), 아니라는 것(확신도 낮은 순), 실패한 것은 맨 뒤
    def order(r):
        if r["match"] is None:
            return (2, 0.0)
        return (0, -r["confidence"]) if r["match"] else (1, r["confidence"])

    results.sort(key=order)
    return {"prompt": prompt, "query": query, "model": llm.model, "results": results}


def save_result(result: dict, out_dir: Path = Path("outputs/search")) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w가-힣]+", "_", result["prompt"]).strip("_")[:40]
    path = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{slug}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return path
