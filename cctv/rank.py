"""후보 정렬 검색(--rank): terra가 한 번 조건·가중치·구역을 답하고, 사진마다 맞은 조건의 가중치를 더해 줄 세운다.

툴로 후보를 고르면 툴 결과를 합집합으로만 합쳐, 요청에 맞는 조건이 겹치는 후보를 먼저 볼 수 없었다.
정렬도 프롬프트와 상관없이 늘 같았다. 그래서 1단계 결과(클래스, 차분, 정지, 빛, 구역, 옆 물체)를
조건으로 보고, 요청마다 terra가 정한 가중치의 합으로 순서를 정한다(2026-12-04 결정, 볼트 노트
"후보 정렬 설계"). 빼는 후보는 없고, 점수가 같으면 영상마다 번갈아 시각 순으로 본다.
"""

from cctv.search import COCO_CLASSES, video_of
from cctv.zones import track_cells, zone_pairs, zone_question

ZONE_WEIGHTS = ("zone_main", "zone_path", "zone_overlap")
MAX_WEIGHT = 10  # 0~5로는 장소 하나가 다른 조건의 합을 넘을 수 없어 넓혔다
FLAGS = ("motion", "light", "static")  # 원하는 값이 true/false인 조건
LATER_LINES = ("W", "M", "R")  # terra가 순서를 정하는 줄(cctv/clip_rank.py). T는 늘 첫 줄이다

RANK_SYSTEM = (
    "You plan a search of fixed CCTV footage. Each candidate is one tracked object with facts from "
    "preprocessing. The candidates are judged one by one by a paid vision model, highest score first, "
    "until the user finds what the request describes. Nothing is thrown away; the order only decides "
    "what is seen first. A candidate's score is the sum of the weights of the conditions it meets.\n"
    "Conditions (weight 0 to 10; 0 means the condition does not matter for this request):\n"
    "- classes: the detector (YOLO, COCO classes) labeled the object as one of these classes.\n"
    "- near: the detector saw an object of one of these classes touching it at the same time "
    "(for example something carried).\n"
    "- motion: the background difference saw real movement there (not only a change of light).\n"
    "- light: only the brightness changed there (lamps, headlights, flashing lights).\n"
    "- static: the object stayed in the same place (for example a parked car).\n"
    "- zone_main: the object was in a zone where the event itself happens.\n"
    "- zone_path: the object was in a zone people or vehicles would use to get there and leave, "
    "where the thing might still be visible because the event itself may not be captured.\n"
    "- zone_overlap: the object was in the cells shared by a chosen pair of zones (for example the part "
    "of a path right next to a place).\n"
    "For motion, light and static, want says which value is wanted. "
    "A weight is how much the condition matters compared with the other conditions; "
    "the weighted sum sets the order, so give a large weight to what matters most. "
    "The detector can miss or mislabel objects, especially small or dark ones. "
    "If the request does not depend on a place (it could be seen anywhere on screen), "
    "give zone_main and zone_path weight 0. "
    "For each camera choose zones: main as few as the request allows, path the ways in and out; "
    "a zone is in at most one group. overlap: choose pairs only when the place in the request is the "
    "border of two zones (for example the path next to a place); otherwise leave it empty and give "
    "zone_overlap weight 0. confident: false if you are not sure which zones the place "
    "in the request means, or if no zone fits it. "
    "Photos are not only ordered by this score (list R). Three more lists of the same photos are sorted by "
    "the similarity between your phrase and images of the photo's time span:\n"
    "- T (tracked object): a crop of the tracked object itself (a person, vehicle or other object the detector "
    "found). Things the object holds or wears are large in the crop. T is always shown first.\n"
    "- W (whole frame): the whole camera frame at that time. Every object seen at the same moment gets the same W score.\n"
    "- M (motion): crops of regions where the background difference saw movement, including things the detector "
    "does not know or missed (animals, small objects). Changes of light are not included.\n"
    "The lists are shown in turns, the same number of photos from each, skipping photos already seen. "
    "order: W, M and R from the most to the least likely to rank the requested scene high. "
    "phrase: a short English caption of what would be visible in the photo, for the similarity search. "
    "subject: what is searched for, a short Korean noun. attributes: the conditions in the request "
    "about the subject, short Korean phrases keeping the request's own words; leave out places. "
    "reason: one sentence in Korean."
)


def _weight() -> dict:
    return {"type": "integer", "minimum": 0, "maximum": MAX_WEIGHT}


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def rank_schema(zone_files: dict) -> dict:
    classes = {"type": "array", "items": {"type": "string", "enum": COCO_CLASSES}}
    props = {
        "classes": _obj({"want": classes, "weight": _weight()}),
        "near": _obj({"want": classes, "weight": _weight()}),
        **{k: _obj({"want": {"type": "boolean"}, "weight": _weight()}) for k in FLAGS},
        "zone_main": _obj({"weight": _weight()}),
        "zone_path": _obj({"weight": _weight()}),
        "zone_overlap": _obj({"weight": _weight()}),
    }
    if zone_files:
        cams = {}
        for cam, zf in zone_files.items():
            names = {"type": "array", "items": {"type": "string", "enum": [z["name"] for z in zf["zones"]]}}
            pairs = [x["name"] for x in zone_pairs(zf)]
            pair = {"type": "array", "items": {"type": "string", "enum": pairs} if pairs else {"type": "string"}}
            cams[cam] = _obj({"main": names, "path": names, "overlap": pair, "confident": {"type": "boolean"}})
        props["zones"] = _obj(cams)
    props |= {"order": {"type": "array", "items": {"type": "string", "enum": list(LATER_LINES)}},
              "phrase": {"type": "string"},
              "subject": {"type": "string"}, "attributes": {"type": "array", "items": {"type": "string"}},
              "reason": {"type": "string"}}
    return _obj(props)


def rank_messages(prompt: str, zone_files: dict) -> list[dict]:
    def listing(zf: dict) -> str:
        pairs = zone_pairs(zf)
        text = "\n".join(f"- {z['name']}: {z['desc']}" for z in zf["zones"])
        return text + ("\nOverlapping pairs:\n" + "\n".join(f"- {x['name']}" for x in pairs) if pairs else "")

    zones = "\n".join(f"[{cam}]\n{listing(zf)}" for cam, zf in zone_files.items())
    user = (f"Zones per camera:\n{zones}\n\n" if zone_files else "No zones.\n\n") + f"요청: {prompt}"
    return [{"role": "system", "content": RANK_SYSTEM}, {"role": "user", "content": user}]


def _clip(w) -> int:
    try:
        return max(0, min(MAX_WEIGHT, int(w)))
    except (TypeError, ValueError):
        return 0


def read_plan(a: dict, zone_files: dict) -> dict:
    """terra의 답을 정리한다. 가중치는 0~10으로 자르고, 없는 클래스·구역 이름은 버린다.

    zones: 카메라 → choose_zones와 같은 형식({"zones", "path", "all", "reason", "unsure"}).
    장소가 상관없으면(구역 가중치가 모두 0) 모든 구역을 고른 것으로 두고 묻지 않는다.
    구역 가중치가 있는데 확신이 없거나 사건이 난 곳을 고르지 않았으면 unsure로 사람에게 묻는다.
    """
    a = a or {}
    plan: dict = {}
    for k in ("classes", "near"):
        c = a.get(k) or {}
        plan[k] = {"want": [x for x in dict.fromkeys(c.get("want") or []) if x in COCO_CLASSES], "weight": _clip(c.get("weight"))}
    for k in FLAGS:
        c = a.get(k) or {}
        plan[k] = {"want": bool(c.get("want")), "weight": _clip(c.get("weight"))}
    for k in ZONE_WEIGHTS:
        plan[k] = {"weight": _clip((a.get(k) or {}).get("weight"))}
    reason = str(a.get("reason", "")).strip()
    place = sum(plan[k]["weight"] for k in ZONE_WEIGHTS) > 0
    zones = {}
    for cam, zf in zone_files.items():
        names = [z["name"] for z in zf["zones"]]
        pairs = [x["name"] for x in zone_pairs(zf)]
        c = (a.get("zones") or {}).get(cam) or {}
        main = [n for n in dict.fromkeys(c.get("main") or []) if n in names]
        path = [n for n in dict.fromkeys(c.get("path") or []) if n in names and n not in main]
        overlap = [n for n in dict.fromkeys(c.get("overlap") or []) if n in pairs]
        if not place:
            zones[cam] = {"zones": names, "path": [], "overlap": [], "all": True, "reason": reason, "unsure": False}
            continue
        every = len(main) == len(names) or not (main or overlap)  # 고른 곳이 없거나 "전부"면 사람에게 묻는다
        zones[cam] = {"zones": names if every else main, "path": [] if every else path, "overlap": overlap,
                      "all": every, "reason": reason, "unsure": every or not c.get("confident", True)}
    plan["zones"] = zones
    plan["subject"] = str(a.get("subject", "")).strip()
    # 보는 순서: T가 늘 처음, 그다음 terra가 고른 순서. 빠뜨린 줄은 뒤에 붙인다
    picked = [x for x in dict.fromkeys(a.get("order") or []) if x in LATER_LINES]
    plan["order"] = ["T", *picked, *(x for x in LATER_LINES if x not in picked)]
    plan["phrase"] = str(a.get("phrase", "")).strip()
    plan["attributes"] = [x for x in dict.fromkeys(str(x).strip() for x in a.get("attributes") or []) if x]
    plan["reason"] = reason
    return plan


def plan_rank(llm, prompt: str, zone_files: dict) -> dict:
    """terra를 한 번 불러(글만) 조건·가중치·구역을 받는다."""
    a = llm.json(rank_messages(prompt, zone_files), rank_schema(zone_files), max_tokens=3000)
    return read_plan(a, zone_files)


def scores(finder, plan: dict, zones: dict) -> dict:
    """사진 → 점수. zones: 카메라 → 정해진 구역(사람이 고쳤을 수 있다). 구역 파일이 없는 카메라는 구역 점수가 없다."""
    w = {k: plan[k]["weight"] for k in ("classes", "near", *FLAGS, *ZONE_WEIGHTS)}
    track_score: dict[str, int] = {}
    for tid, t in finder.tracks.items():
        s = w["classes"] * (t.cls in plan["classes"]["want"])
        s += w["motion"] * ((t.group in (1, 3) and not t.light) == plan["motion"]["want"])
        s += w["light"] * (t.light == plan["light"]["want"])
        s += w["static"] * (t.static == plan["static"]["want"])
        cam = finder.camera_of.get(video_of(tid))
        z = zones.get(cam)
        if z and cam in finder.zone_files:
            zf = finder.zone_files[cam]
            cells = track_cells(t.boxes, zf)
            zc = {x["name"]: set(x["cells"]) for x in [*zf["zones"], *zone_pairs(zf)]}
            touch = lambda names: any(cells & zc[n] for n in names)  # noqa: E731
            if not z["all"]:  # "전부"면 사건이 난 곳 점수는 모두 같아 더하지 않는다
                s += w["zone_main"] * touch(z["zones"])
            s += w["zone_path"] * touch(z["path"]) + w["zone_overlap"] * touch(z.get("overlap", []))
        track_score[tid] = s
    near = set(plan["near"]["want"])
    out = {}
    for p in finder.photos:
        out[p] = track_score[p[0]] + (w["near"] * finder.near(p, near) if w["near"] and near else 0)
    return out


def tiers(finder, score: dict) -> list[tuple[int, list]]:
    """[(점수, 사진들)], 높은 점수부터. 같은 점수 안에서는 영상마다 번갈아(영상 안 몇 번째 트랙인지), 시각 순."""
    by: dict[int, list] = {}
    for p in sorted(score):
        by.setdefault(score[p], []).append(p)
    out = []
    for s in sorted(by, reverse=True):
        ts = finder.tracks
        tids = sorted({tid for tid, _ in by[s]}, key=lambda tid: (video_of(tid), ts[tid].start_ms, tid))
        nth, seen = {}, {}
        for tid in tids:
            v = video_of(tid)
            nth[tid] = seen.get(v, 0)
            seen[v] = nth[tid] + 1
        out.append((s, sorted(by[s], key=lambda p: (nth[p[0]], video_of(p[0]), ts[p[0]].start_ms, p[0], p[1]))))
    return out


def rank_zone_question(choice: dict, camera: str, prompt: str, zone_file: dict, zones_dir) -> dict:
    """사람에게 물을 글과 선택지: 구역 이름들 뒤에 겹친 쌍 이름들. 고른 구역은 사건이 난 곳, 고른 쌍은 겹친 부분."""
    q = zone_question(choice, camera, prompt, zone_file, zones_dir)
    names, pairs = q["options"], [x["name"] for x in zone_pairs(zone_file)]
    default = [] if choice["all"] else q["default"]
    default += [len(names) + pairs.index(n) for n in choice.get("overlap", [])]
    text = q["text"].replace("어느 구역을 볼까요?", "어느 구역(또는 겹친 부분)을 볼까요?")
    if choice.get("overlap"):
        text += f"\n모델이 고른 겹친 부분: {', '.join(choice['overlap'])}"
    return {"text": text, "options": [*names, *pairs], "multi": True, "default": default or None}


def zones_by_answer(choice: dict, zone_file: dict, answer: list[int]) -> dict:
    """사람이 고른 번호들 → 정해진 구역. 오가는 길은 모델이 고른 그대로(고른 구역은 뺀다)."""
    names, pairs = [z["name"] for z in zone_file["zones"]], [x["name"] for x in zone_pairs(zone_file)]
    main = [names[i] for i in answer if i < len(names)]
    overlap = [pairs[i - len(names)] for i in answer if len(names) <= i < len(names) + len(pairs)]
    every = len(main) == len(names)
    path = [] if every else [n for n in choice.get("path", []) if n not in main]
    return {**choice, "zones": names if every else main, "path": path, "overlap": overlap,
            "all": every, "unsure": False, "by": "human"}
