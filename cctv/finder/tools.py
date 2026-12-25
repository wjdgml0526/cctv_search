"""새 검색에서 계획 LLM이 부르는 도구: overview, look, rank, judge, run_code, scan_pose, set_scope, coverage,
sample_gaps, show, ask, set_mode, finish.

judge는 따로 판단 모델을 부른다(judge.py: 로컬 Qwen3.6이면 GPU 시간, terra면 돈이 든다). look이 만든 사진은 다음 계획 호출의 입력이 되어 그때 비용이 든다.
도구 결과는 계획 LLM이 읽을 짧은 글(JSON)이고, 장면은 번호로 넘긴다. 장면 전체는 루프 상태에 쌓아 두고
이름 붙은 묶음(set)으로 다시 부른다. 예전 검색 코드(tools, rank, clip_rank, search)는 쓰지 않는다.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from cctv.clip_index import KINDS, MOTION, TRACK, WHOLE, ClipIndex, load_index
from cctv.finder import photos, pose
from cctv.finder.gpu import gpu_lock
from cctv.finder.photos import Scene
from cctv.track import load_tracks
from cctv.video import camera_key, start_time_or_none

MAX_LOOK = 8  # look 한 번에 볼 시각 수
MAX_SHOW = 40  # 도구 결과에 적는 장면 수
MAX_KEEP = 300  # 묶음에 담아 두는 장면 수
SCENE_HALF_MS = 1000.0  # CLIP 표본 하나를 장면으로 만들 때 앞뒤 길이
NMS_MS = 4000.0  # 같은 영상·같은 종류에서 이보다 가까운 표본은 같은 장면으로 본다
MIX_TAKE = 5  # mix: 종류마다 번갈아 꺼낼 장수
MAX_JUDGE = 40  # judge 한 번에 볼 장면 수
MAX_SHOTS = 12  # judge 장면 하나의 사진(순간) 수
MAX_CODE_SCENES = 3000  # run_code 결과에서 받는 장면 수(끝까지 확인의 묶음은 잘리면 안 된다)


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required, "additionalProperties": False}}


TOOLS = [
    _fn("overview", "검색할 영상들의 요약: 길이, 시작 시각, 카메라, 화면 크기, 구역 이름과 위치, "
        "YOLO가 본 물체 수, 준비된 데이터. 돈이 들지 않는다. 처음에 한 번 부른다.", {}, []),
    _fn("look", "영상의 정해진 시각 화면을 직접 본다(한 번에 8장까지). 구역 이름을 믿기 전에 실제 위치를 확인하거나, "
        "장면 하나를 대충 볼 때 쓴다. 사진은 다음 호출의 입력이 되어 비용이 든다(화면 4장에 약 650토큰).",
        {"video": {"type": "string"}, "at_ms": {"type": "array", "items": {"type": "number"}},
         "mode": {"type": "string", "enum": ["frame", "crop"], "description": "frame: 화면 전체, crop: box만 잘라 크게"},
         "box": {"type": ["array", "null"], "items": {"type": "integer"},
                 "description": "[x1, y1, x2, y2] 원본 좌표. frame이면 빨간 테두리, crop이면 자를 곳"}},
        ["video", "at_ms", "mode", "box"]),
    _fn("rank", "SigLIP 2 이미지-글 유사도로 장면을 찾아 점수 순 묶음(set)을 만든다. 돈이 들지 않는다. "
        "phrase는 영어 짧은 묘사. kind: track(트랙 박스, 사람이 든 물건·옷), whole(화면 전체, 장면·빛·행동), "
        "motion(차분 덩어리, YOLO가 못 잡은 움직임), mix(세 종류를 order 순서로 5개씩 번갈아). "
        "점수는 같은 종류 안 백분위(0~1)다. 정답이 위에 온다는 보장은 없다.",
        {"phrase": {"type": "string"}, "kind": {"type": "string", "enum": ["track", "whole", "motion", "mix"]},
         "order": {"type": ["array", "null"], "items": {"type": "string", "enum": list(KINDS)},
                   "description": "mix일 때 종류 순서. null이면 track, whole, motion"},
         "videos": {"type": ["array", "null"], "items": {"type": "string"}, "description": "null이면 모두"},
         "name": {"type": "string", "description": "묶음 이름(나중에 이 이름으로 부른다)"}},
        ["phrase", "kind", "order", "videos", "name"]),
    _fn("judge", "장면마다 순간별 사진(최대 12장)을 만들어 판단 모델에게 질문의 답(yes/no/unsure와 이유)을 받는다. "
        "판단 모델과 비용은 지시문에 적혀 있다. 같은 질문으로 이미 본 장면은 다시 보내지 않는다. "
        "한 번에 40장면까지. 비용 한도에 걸리면 남은 장면은 보지 않고 멈춘다.",
        {"question": {"type": "string", "description": "사진만 보고 답할 수 있는 구체적인 질문(한국어)"},
         "set": {"type": ["string", "null"], "description": "이 묶음에서 아직 이 질문으로 안 본 장면을 순서대로"},
         "scene_ids": {"type": ["array", "null"], "items": {"type": "string"}, "description": "set 대신 장면 번호"},
         "limit": {"type": "integer", "description": "볼 장면 수(1~40)"},
         "mode": {"type": "string", "enum": ["crop", "frame"],
                  "description": "crop: 대상만 크게(물건·옷·손동작), frame: 화면 전체에 대상 표시(위치·이동)"},
         "step_ms": {"type": "number", "description": "칸 사이 간격 ms(200~2000). 짧은 동작은 짧게"}},
        ["question", "set", "scene_ids", "limit", "mode", "step_ms"]),
    _fn("run_code", "분석용 파이썬 코드를 격리된 곳에서 돌린다. 돈은 들지 않지만 시간과 GPU를 쓴다. "
        "네트워크와 API 키는 없고, 이 검색의 영상과 전처리 결과만 읽을 수 있다(/data/manifest.json에 경로). "
        "쓸 수 있는 곳은 /work, /tmp뿐이다. numpy, opencv(cv2), torch, ultralytics, transformers와 "
        "cctv 패키지(/app/cctv)를 쓸 수 있고, 가중치는 /app/weights(yolo26l.pt, yolo26l-pose.pt 등)에 있다. "
        "자세(scan_pose 결과)는 cctv.finder.pose_features로 계산한다: people(파일 → 샘플별 사람), "
        "link(사람별 시간 줄로 잇기), spans(조건이 참인 순간을 구간으로), to_scenes(scenes 형식으로). "
        "조건 함수: wrist_to_hip(손목~엉덩이 거리/몸통, 주머니), hand_in(손목이 상자 안), "
        "wrist_below_knee(바닥에 내려놓기·집기), falls(넘어짐). "
        "결과는 /work/result.json에 open(..., 'w')로 JSON을 쓴다(256KB까지). 그 안에 scenes "
        "([{video, start_ms, end_ms, box|null, track|null, note}])가 있으면 name 묶음으로 만든다. "
        "표준 출력은 끝 8000자만 돌아온다. 사진을 LLM에 보낼 수 없다(사진은 look·judge로).",
        {"purpose": {"type": "string", "description": "무엇을 왜 하는지 한 줄"},
         "code": {"type": "string"},
         "videos": {"type": ["array", "null"], "items": {"type": "string"}, "description": "null이면 모두"},
         "timeout_s": {"type": "integer", "description": "최대 실행 시간(초, 3600까지). 1800을 넘고 GPU를 쓰면 사람에게 먼저 묻는다"},
         "gpu": {"type": "boolean"},
         "name": {"type": ["string", "null"], "description": "scenes를 담을 묶음 이름"}},
        ["purpose", "code", "videos", "timeout_s", "gpu", "name"]),
    _fn("scan_pose", "고른 영상·구간에서 일정 간격으로 YOLO 자세 모델(사람 상자 + 관절 17개)을 돌려 저장한다. "
        "전처리에서 영상 전체를 0.5초 간격으로 훑어 둔다(overview의 ready에 pose, 간격별 훑은 비율). "
        "더 촘촘히 봐야 하거나 아직 훑지 않은 영상·구간만 부른다. "
        "돈은 들지 않고 GPU 시간이 든다(1시간 영상 0.5초 간격에 약 3분). 이미 훑은 구간은 다시 하지 않고, "
        "다음 검색에서도 다시 쓴다. 결과는 run_code에서 manifest의 pose 경로로 읽고 cctv.finder.pose_features로 계산한다. 30분을 넘을 것 같으면 먼저 묻는다.",
        {"videos": {"type": ["array", "null"], "items": {"type": "string"}, "description": "null이면 모두"},
         "start_ms": {"type": ["number", "null"]}, "end_ms": {"type": ["number", "null"]},
         "step_ms": {"type": "number", "description": "간격 ms(200~2000). 손 동작은 짧게"}},
        ["videos", "start_ms", "end_ms", "step_ms"]),
    _fn("set_scope", "끝까지 확인(all)에서 '다 봤다'의 기준을 정한다: 볼 영상과 시간 구간, 훑기 방식, 빠짐없이 판단할 "
        "장면 묶음, 빈 구간 표본 수. 이 기준을 다 채우기 전에는 finish(candidates/not_found)가 거절된다. "
        "묶음은 run_code로 영상 전체에서 조건에 맞는 장면을 빠짐없이 뽑은 것이어야 한다(rank 묶음은 유사도 상위 "
        "일부라 안 된다).",
        {"videos": {"type": ["array", "null"], "items": {"type": "string"}, "description": "null이면 모두"},
         "start_ms": {"type": ["number", "null"]}, "end_ms": {"type": ["number", "null"]},
         "scan": {"type": "string", "enum": ["pose", "tracks"],
                  "description": "pose: scan_pose로 훑어야 함, tracks: 준비 단계 YOLO 훑기로 충분"},
         "step_ms": {"type": "number", "description": "pose일 때 필요한 훑기 간격"},
         "sets": {"type": "array", "items": {"type": "string"},
                  "description": "모든 장면을 판단해야 할 묶음(run_code가 빠짐없이 뽑은 것, 하나 이상)"},
         "gap_samples": {"type": "integer", "description": "빈 구간 표본 수(기본 20)"},
         "criteria": {"type": "string", "description": "사람이 읽을 기준 설명"}},
        ["videos", "start_ms", "end_ms", "scan", "step_ms", "sets", "gap_samples", "criteria"]),
    _fn("coverage", "지금까지 본 범위를 층별로 센다(훑음 → 장면으로 잡힘 → 판단함 → 보여 줌)와 끝까지 확인에 남은 조건. "
        "돈이 들지 않는다.", {}, []),
    _fn("sample_gaps", "범위 안에서 잡힌 장면이 덮지 않은 시간 중 무작위로 짧은 장면을 골라 'gaps' 묶음에 더한다. "
        "judge(mode=frame)로 보고, 하나도 안 나오면 놓쳤을 수 있는 비율의 상한을 결과에 쓴다.",
        {"n": {"type": "integer", "description": "표본 수(1~60)"}}, ["n"]),
    _fn("show", "후보 장면을 지금 사람에게 보여 준다(검색은 계속된다). 하나 찾기에서 그럴듯한 후보가 나오면 바로 쓴다.",
        {"scene_ids": {"type": "array", "items": {"type": "string"}}, "note": {"type": "string"}},
        ["scene_ids", "note"]),
    _fn("ask", "사람에게 묻고 답을 기다린다. 요청이 모호해 결과가 크게 달라질 때만 쓴다. 비용은 묻지 않는다(코드가 묻는다).",
        {"question": {"type": "string"}, "options": {"type": ["array", "null"], "items": {"type": "string"}}},
        ["question", "options"]),
    _fn("set_mode", "검색 방식을 정한다. one: 하나 찾으면 끝, all: 빠짐없이 확인. 처음에 한 번 정하고, 사용자가 바꾸면 따른다.",
        {"mode": {"type": "string", "enum": ["one", "all"]}, "reason": {"type": "string"}}, ["mode", "reason"]),
    _fn("finish", "검색을 끝낸다. 찾은 후보와 이유, 본 범위와 보지 않은 것을 요약한다.",
        {"status": {"type": "string", "enum": ["candidates", "not_found", "stopped"]},
         "summary": {"type": "string"},
         "scene_ids": {"type": "array", "items": {"type": "string"}, "description": "사람에게 보여 줄 장면 번호"}},
        ["status", "summary", "scene_ids"]),
]


class Workspace:
    """검색할 영상들과 전처리 캐시를 읽는 곳. 도구 함수는 (결과 글, 상태 변경)을 돌려준다."""

    def __init__(self, videos: list[str], cache: Path = Path("cache"), zones_dir: Path = Path("cache/zones_terra"),
                 encoder=None, out_dir: Path | None = None):
        self.videos, self.cache, self.zones_dir = sorted(videos), cache, zones_dir
        self._encoder, self.out_dir = encoder, out_dir
        self._indexes: dict[str, ClipIndex] = {}
        self._probe: dict[str, tuple] = {}
        self._tracks: dict[str, dict] = {}
        self.pose_dir = cache / "pose"

    # --- 영상 정보 ---

    def source(self, video: str) -> Path:
        return photos.source_of(video, self.cache / "motion")

    def probe(self, video: str) -> tuple[tuple[int, int], float | None]:
        if video not in self._probe:
            self._probe[video] = photos.probe(self.source(video))
        return self._probe[video]

    def _check(self, video: str) -> None:
        if video not in self.videos:
            raise ValueError(f"검색 범위에 없는 영상: {video}")

    def overview(self) -> dict:
        out = []
        for v in self.videos:
            item: dict = {"video": v}
            try:
                src = self.source(v)
            except OSError:
                out.append(item | {"error": "전처리(motion)가 없다"})
                continue
            size, dur = self.probe(v)
            start = start_time_or_none(src)
            cam = camera_key(src)
            item |= {"camera": cam, "start": start.isoformat(timespec="seconds") if start else None,
                     "duration_s": round(dur / 1000, 1) if dur else None, "frame_size": list(size)}
            sweep = self.cache / "sweep" / f"{v}.json"
            if sweep.exists():
                c, still = Counter(), Counter()
                for _, dets in json.loads(sweep.read_text())["samples"]:
                    for d in dets:
                        (still if d[6] else c)[d[0]] += 1
                item["yolo_2fps_moving"] = dict(c.most_common(8))
                item["yolo_2fps_static"] = dict(still.most_common(5))
            zf = self.zones_dir / f"{cam}.json"
            if zf.exists():
                item["zones"] = zone_boxes(json.loads(zf.read_text()))
            item["ready"] = [k for k, p in (("tracks", self.cache / "candidates" / v / "tracks.json"),
                                            ("clip", self.cache / "clip" / v / "index.json")) if p.exists()]
            if pd := self.pose_ready(v, dur):
                item["ready"].append("pose")
                item["pose"] = pd
            out.append(item)
        return {"videos": out, "note": "구역은 모델이 붙인 이름이라 틀릴 수 있다. 중요하면 look으로 확인한다."}

    # --- look ---

    def look(self, video: str, at_ms: list[float], mode: str, box: list[int] | None) -> tuple[dict, list[photos.Photo]]:
        self._check(video)
        if not at_ms:
            raise ValueError("at_ms가 비었다")
        if len(at_ms) > MAX_LOOK:
            raise ValueError(f"한 번에 {MAX_LOOK}장까지 볼 수 있다: {len(at_ms)}장")
        size, dur = self.probe(video)
        if dur is not None and max(at_ms) > dur:
            raise ValueError(f"영상 길이({dur:.0f}ms)를 넘은 시각이 있다")
        ps = photos.plan_times(video, at_ms, mode, tuple(box) if box else None, size, self.out_dir)
        photos.make(ps, self.source)
        return {"photos": len(ps), "tokens": sum(p.tokens for p in ps),
                "times_ms": sorted(at_ms), "note": "사진은 이 결과 다음에 붙는다"}, ps

    # --- judge ---

    def track_boxes(self, video: str) -> dict[str, list]:
        if video not in self._tracks:
            f = self.cache / "candidates" / video / "tracks.json"
            self._tracks[video] = {t.id: t.boxes for t in load_tracks(f)} if f.exists() else {}
        return self._tracks[video]

    def scene_photos(self, scene: Scene, mode: str, step_ms: float) -> list[photos.Photo]:
        """judge에 보낼 장면 사진(순간마다 낱장)을 만든다. 트랙 장면은 트랙 박스를 따라간다.
        자를 곳이 없으면 화면 전체로."""
        self._check(scene.video)
        _, dur = self.probe(scene.video)
        boxes = self.track_boxes(scene.video).get(scene.track) if scene.track else None
        if mode == "crop" and scene.box is None and not boxes:
            mode = "frame"
        ps = photos.plan_singles(scene, max(200.0, min(2000.0, step_ms)), 0.0, mode, boxes, MAX_SHOTS, dur, self.out_dir)
        photos.make(ps, self.source)
        return ps

    # --- scan_pose ---

    def pose_ready(self, video: str, dur: float | None) -> dict | None:
        """이미 훑어 둔 자세(전처리나 지난 검색): 간격마다 훑은 비율. 없으면 None."""
        data = pose.load(pose.pose_path(video, self.pose_dir))
        steps = sorted({float(st) for _, _, st in data.get("scanned", [])})
        if not steps:
            return None
        out = {}
        for st in steps:
            done = pose.total(pose.scanned(data, st))
            out[f"{st:.0f}ms"] = round(min(1.0, done / dur), 3) if dur else round(done / 1000, 1)
        return {"scanned_ratio" if dur else "scanned_s": out}

    def pose_todo(self, videos: list[str] | None, start_ms: float | None, end_ms: float | None,
                  step_ms: float) -> dict[str, list]:
        """영상마다 아직 이 간격으로 훑지 않은 구간."""
        from cctv.finder.coverage import video_range

        out = {}
        for v in videos or self.videos:
            self._check(v)
            try:
                _, dur = self.probe(v)
            except OSError:
                continue
            r = video_range({"start_ms": start_ms, "end_ms": end_ms}, dur)
            out[v] = pose.subtract([r], pose.scanned(pose.load(pose.pose_path(v, self.pose_dir)), step_ms))
        return out

    def pose_estimate_s(self, args: dict) -> float:
        step = _clamp_step(args.get("step_ms"))
        todo = self.pose_todo(args.get("videos"), args.get("start_ms"), args.get("end_ms"), step)
        return sum(pose.estimate_s(iv, step) for iv in todo.values())

    def scan_pose(self, args: dict, timeout_s: float) -> tuple[dict, float]:
        """(결과, GPU 초)."""
        step = _clamp_step(args.get("step_ms"))
        todo = self.pose_todo(args.get("videos"), args.get("start_ms"), args.get("end_ms"), step)
        res, gpu_s = {}, 0.0
        for v, iv in todo.items():
            path = pose.pose_path(v, self.pose_dir)
            data = pose.load(path)
            item = {"scanned_now_s": round(pose.total(iv) / 1000, 1)}
            if iv:
                # 판단 서버·전처리와 GPU를 나눠 쓰지 않는다. 전처리 pose 단계도 같은 파일을 쓰므로
                # 잠금 안에서 다시 읽고 저장한다(기다리는 동안 전처리가 훑었으면 그 구간은 건너뛴다)
                with gpu_lock():
                    data = pose.load(path)
                    iv = pose.subtract(iv, pose.scanned(data, step))
                    samples, secs = pose.run_scan(self.source(v), iv, step, timeout_s) if iv else ([], 0.0)
                    for s, e in iv:
                        data = pose.merge(data, [x for x in samples if s <= x[0] <= e], s, e, step)
                    if iv:
                        pose.save(path, data)
                gpu_s += secs
                item["scanned_now_s"] = round(pose.total(iv) / 1000, 1)
                item["seconds"] = round(secs, 1)
            item["samples_total"] = len(data["samples"])
            item["samples_with_people"] = sum(bool(d) for _, d in data["samples"])
            res[v] = item
        return {"step_ms": step, "videos": res}, gpu_s

    # --- run_code ---

    def code_data(self, videos: list[str] | None, manifest_dir: Path) -> dict[str, Path]:
        """격리 실행에서 읽을 파일: 안쪽 경로 → 바깥 경로. /data/manifest.json에 영상마다 경로와 정보를 적는다."""
        vids = videos or self.videos
        for v in vids:
            self._check(v)
        data: dict[str, Path] = {}
        manifest: dict = {"videos": {}, "note": "시각은 영상 안 ms. 트랙 boxes는 [ms, x1, y1, x2, y2]. "
                          "sweep samples는 [ms, [[cls, conf, x1, y1, x2, y2, static], ...]]. "
                          "pose samples는 [ms, [[conf, x1, y1, x2, y2, 관절 17개 × (x, y, 확신도 0~100)], ...]] "
                          "(COCO 순서: 코, 왼눈, 오른눈, 왼귀, 오른귀, 왼어깨, 오른어깨, 왼팔꿈치, 오른팔꿈치, 왼손목, "
                          "오른손목, 왼엉덩이, 오른엉덩이, 왼무릎, 오른무릎, 왼발목, 오른발목), scanned는 [[시작, 끝, 간격]]."}
        for v in vids:
            try:
                src = self.source(v)
            except OSError:
                continue
            size, dur = self.probe(v)
            item: dict = {"video": f"/data/videos/{src.name}", "duration_ms": dur, "frame_size": list(size)}
            data[item["video"]] = src
            start = start_time_or_none(src)
            item["start"] = start.isoformat(timespec="seconds") if start else None
            for k, rel in (("sweep", f"sweep/{v}.json"), ("motion", f"motion/{v}.json"),
                           ("tracks", f"candidates/{v}/tracks.json"), ("clip_index", f"clip/{v}/index.json"),
                           ("clip_embeddings", f"clip/{v}/embeddings.npy")):
                f = self.cache / rel
                if f.exists():
                    item[k] = f"/data/cache/{rel}"
                    data[item[k]] = f
            pf = pose.pose_path(v, self.pose_dir)
            if pf.exists():
                item["pose"] = f"/data/cache/pose/{v}.json"
                data[item["pose"]] = pf
            manifest["videos"][v] = item
        text = json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True)
        manifest_dir.mkdir(parents=True, exist_ok=True)
        mf = manifest_dir / f"manifest-{hashlib.sha1(text.encode()).hexdigest()[:12]}.json"
        mf.write_text(text)
        data["/data/manifest.json"] = mf
        return data

    def code_scenes(self, items: list, source: str) -> tuple[list[Scene], list[str]]:
        """run_code가 낸 장면을 검사해 받는다. 틀린 것은 이유와 함께 버린다."""
        out, bad = [], []
        for i, d in enumerate(items[:MAX_CODE_SCENES]):
            try:
                v = d["video"]
                self._check(v)
                _, dur = self.probe(v)
                s, e = float(d["start_ms"]), float(d["end_ms"])
                if not 0 <= s <= e or (dur is not None and s > dur):
                    raise ValueError(f"시각이 틀렸다: {s}~{e}")
                box = d.get("box")
                if box is not None:
                    box = tuple(int(x) for x in box)
                    if len(box) != 4 or box[0] >= box[2] or box[1] >= box[3]:
                        raise ValueError(f"box가 틀렸다: {box}")
                out.append(Scene(v, s, min(e, dur) if dur else e, box=box, track=d.get("track") or None,
                                 source=source, note=str(d.get("note", ""))[:200]))
            except (KeyError, TypeError, ValueError) as e:
                bad.append(f"{i}: {type(e).__name__}: {e}")
        if len(items) > MAX_CODE_SCENES:
            bad.append(f"{MAX_CODE_SCENES}개를 넘는 {len(items) - MAX_CODE_SCENES}개는 받지 않았다")
        return out, bad

    # --- rank ---

    def index(self, video: str) -> ClipIndex | None:
        if video not in self._indexes:
            d = self.cache / "clip" / video
            if not (d / "index.json").exists():
                return None
            self._indexes[video] = load_index(d)
        return self._indexes[video]

    def encode(self, phrase: str) -> np.ndarray:
        if self._encoder is None:
            # 모델은 처음 부를 때 GPU에 올린다
            from cctv.clip_index import SiglipEncoder

            self._encoder = SiglipEncoder()
        return self._encoder.texts([phrase])[0]

    def rank(self, phrase: str, kind: str, order: list[str] | None, videos: list[str] | None) -> tuple[list[Scene], list[str]]:
        """점수 순 장면들과, 색인이 없어 못 본 영상들."""
        vids = videos or self.videos
        for v in vids:
            self._check(v)
        idx = {v: self.index(v) for v in vids}
        missing = [v for v, i in idx.items() if i is None]
        idx = {v: i for v, i in idx.items() if i is not None}
        if not idx:
            return [], missing
        vec = self.encode(phrase)
        if kind == "mix":
            lines = {k: ranked(idx, vec, k) for k in (order or [TRACK, WHOLE, MOTION])}
            return interleave(lines, MIX_TAKE)[:MAX_KEEP], missing
        return ranked(idx, vec, kind)[:MAX_KEEP], missing


def zone_boxes(zone_file: dict) -> list[dict]:
    """구역마다 이름, 설명, 칸들을 감싼 상자(원본 좌표)."""
    from cctv.zones import ZoneParams, cell_rect

    cols, rows = zone_file.get("grid", [8, 6])
    p = ZoneParams(cols=cols, rows=rows)
    size = tuple(zone_file["frame_size"])
    out = []
    for z in zone_file["zones"]:
        rs = [cell_rect(c, size, p) for c in z["cells"]]
        box = [min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs)]
        out.append({"name": z["name"], "desc": z.get("desc", ""), "box": box})
    return out


def percentile(x: np.ndarray) -> np.ndarray:
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r / max(1, len(x) - 1)


def ranked(indexes: dict[str, ClipIndex], vec: np.ndarray, kind: str) -> list[Scene]:
    """한 종류의 표본을 모든 영상에 걸쳐 점수 순으로. 같은 영상에서 NMS_MS 안의 표본은 하나로 친다.
    트랙은 트랙마다 따로 친다(같은 때 다른 사람)."""
    if kind not in KINDS:
        raise ValueError(f"없는 종류: {kind}")
    rows, sims = [], []
    for v, ix in indexes.items():
        ii = [i for i, r in enumerate(ix.rows) if r[1] == kind]
        if ii:
            rows += [(v, ix.rows[i]) for i in ii]
            sims.append(ix.emb[ii] @ np.asarray(vec, np.float32))
    if not rows:
        return []
    s = np.concatenate(sims)
    pct = percentile(s)
    picked: dict[tuple, list[float]] = {}
    out = []
    for i in np.argsort(-s, kind="stable"):
        v, r = rows[i]
        key = (v, r[2] if kind == TRACK else "")
        near = picked.setdefault(key, [])
        if any(abs(r[0] - t) < NMS_MS for t in near):
            continue
        near.append(r[0])
        box = None if kind == WHOLE else tuple(int(x) for x in r[3:7])
        out.append(Scene(v, max(0.0, r[0] - SCENE_HALF_MS), r[0] + SCENE_HALF_MS, box=box,
                         track=(r[2] or None) if kind == TRACK else None, source=f"clip:{kind}",
                         extra={"score": round(float(pct[i]), 3), "sim": round(float(s[i]), 4), "at_ms": r[0]}))
        if len(out) >= MAX_KEEP:
            break
    return out


def interleave(lines: dict[str, list[Scene]], take: int) -> list[Scene]:
    """줄 순서대로 take개씩 번갈아 꺼낸다. 이미 꺼낸 장면(같은 번호)은 건너뛴다."""
    out, seen, pos = [], set(), dict.fromkeys(lines, 0)
    while True:
        moved = False
        for k, line in lines.items():
            got = 0
            while got < take and pos[k] < len(line):
                sc = line[pos[k]]
                pos[k] += 1
                if sc.id not in seen:
                    seen.add(sc.id)
                    out.append(sc)
                    got += 1
                    moved = True
        if not moved:
            return out


def scene_rows(scenes: list[Scene], limit: int = MAX_SHOW) -> list[dict]:
    """도구 결과에 적을 장면 줄(짧게)."""
    rows = []
    for sc in scenes[:limit]:
        r = {"id": sc.id, "video": sc.video, "start_ms": round(sc.start_ms), "end_ms": round(sc.end_ms)}
        if sc.box:
            r["box"] = list(sc.box)
        if sc.track:
            r["track"] = sc.track
        r |= {k: sc.extra[k] for k in ("score",) if k in sc.extra}
        rows.append(r)
    return rows


def _clamp_step(step) -> float:
    return max(200.0, min(2000.0, float(step or 500)))
