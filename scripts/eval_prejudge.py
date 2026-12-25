"""로컬 VLM 사전 판단 시험: judge에 보내기 전에 로컬 모델이 "확실히 아님"을 걸러도 되는지 잰다.

두 가지를 본다.
1. meva: MEVA 정답 라벨. 물건 집기·내려놓기 장면(양성)과 그 행동이 없는 사람 장면(음성)을 judge와 같은
   사진(crop, 250ms 간격)으로 만들어 로컬 모델에 묻는다. 양성에 no라고 한 비율 = 사전 판단으로 놓치는 비율,
   음성에 no라고 한 비율 = 걸러 내 아끼는 비율.
2. web4: 실제 검색(web-4, 편의점 절도)에서 terra가 답한 265장면(no 17, unsure 248)을 같은 사진·질문으로
   다시 묻고 terra 답과 맞춰 본다. 정답 라벨이 아니라 일치도다.

실행(프로젝트 폴더에서, 시험용 가상환경):
    PYTHONPATH=. ~/venvs/cctv-eval/bin/python scripts/eval_prejudge.py meva
    PYTHONPATH=. ~/venvs/cctv-eval/bin/python scripts/eval_prejudge.py web4
    PYTHONPATH=. ~/venvs/cctv-eval/bin/python scripts/eval_prejudge.py report
답은 outputs/eval/prejudge/<모델 짧은 이름>/<시험>.jsonl에 한 줄씩 쌓고, 끊겨도 이어 간다.
"""

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

from cctv.finder import photos
from cctv.finder.judge import JSON_NOTE, SCHEMA, SYSTEM
from cctv.finder.photos import Scene
from scripts import meva_acts

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
OUT = Path("outputs/eval/prejudge")
STEP_MS = 250.0
MAX_SHOTS = 12  # tools.MAX_SHOTS와 같게
PAD_MS = 500.0  # 정답 구간 앞뒤 여유
MIN_LEN_MS = 2000.0  # 0.6초짜리 행동도 장면은 2초 이상으로
N_POS, N_NEG = 60, 120
SEED = 0

QUESTIONS = {
    "person_puts_down_object": "가운데 사람이 손에 들고 있던 물건을 바닥이나 다른 곳에 내려놓는 모습이 보이나요?",
    "person_picks_up_object": "가운데 사람이 바닥이나 다른 곳에 있던 물건을 집어 드는 모습이 보이나요?",
}
# 음성 장면에서 뺄 행동(손에 물건을 다루는 행동이라 정답과 헷갈리면 안 된다)
HANDS = {"person_puts_down_object", "person_picks_up_object", "person_transfers_object",
         "person_carries_heavy_object", "person_loads_vehicle", "person_unloads_vehicle", "hand_interacts_with_person"}

# web-4 검색(2026-12-22 21:17~) 때 terra가 받은 판단 지시문(커밋 5bcebb9). 21:50 ed87946에서 unsure를 줄이게 고쳤다
OLD_SYSTEM = """너는 CCTV 사진을 보고 질문에 답하는 판단자다.
- 사진 한 장에 여러 칸이 있고, 칸 위에 그 순간의 시각이 적혀 있다. 칸은 시간 순서다.
- 빨간 테두리가 있으면 그 안이 볼 대상이다. 잘라 확대한 사진이면 가운데가 대상이다.
- 사진에서 보이는 것만으로 답한다. 확실하지 않으면 unsure로 답한다.
- reason은 무엇을 보고 그렇게 판단했는지 한국어 한두 문장으로 쓴다.
- at_ms는 가장 잘 보이는 칸의 시각(영상 안 ms)을 알면 적고, 모르면 null이다."""
SYSTEMS = {"new": SYSTEM, "old": OLD_SYSTEM}

VIDEO_FPS = 2.0  # llama.cpp는 영상에서 초당 2프레임을 뽑는다. 250ms 간격 칸을 다 넣으려고 2배 느린 영상으로 만든다
VIDEO_NOTE = ("\n사진 대신 영상 하나로 준다. 영상의 프레임 하나가 사진의 칸 하나이고, 가운데가 볼 대상이다. "
              "영상은 실제보다 느리게 만들었다(실제 0.25초 간격을 0.5초로). 프레임들의 실제 영상 안 시각(ms): {}")

FRAMES_NOTE = ("\n격자 사진 대신 프레임을 한 장씩 시간 순서로 준다. 사진 한 장이 칸 하나이고, 가운데가 볼 대상이다. "
               "프레임들의 실제 영상 안 시각(ms): {}")



class LocalJudge:
    def __init__(self, model: str = MODEL, revision: str = REVISION, max_pixels: int = 960 * 800,
                 system: str = SYSTEM):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch, self.system = torch, system
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, revision=revision, dtype=torch.bfloat16, device_map="cuda").eval()
        self.proc = AutoProcessor.from_pretrained(model, revision=revision, max_pixels=max_pixels)

    def __call__(self, question: str, paths: list[str], times_ms: list[int]) -> tuple[dict, dict]:
        from PIL import Image

        content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in paths]
        note = f"\n칸들의 영상 안 시각(ms): {times_ms}" if times_ms else ""
        content.append({"type": "text", "text": f"질문: {question}{note}"})
        msgs = [{"role": "system", "content": [{"type": "text", "text": self.system + JSON_NOTE}]},
                {"role": "user", "content": content}]
        x = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                          return_tensors="pt").to(self.model.device)
        t0 = time.time()
        with self.torch.no_grad():
            y = self.model.generate(**x, max_new_tokens=256, do_sample=False)
        text = self.proc.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        info = {"in_tokens": int(x["input_ids"].shape[1]), "out_tokens": int(y.shape[1] - x["input_ids"].shape[1]),
                "sec": round(time.time() - t0, 2), "vram_gb": round(self.torch.cuda.max_memory_allocated() / 1e9, 2)}
        return parse(text), info


class LlamaJudge:
    """llama.cpp 서버(llama-server, OpenAI 호환 /v1/chat/completions)에 묻는다. GGUF 모델용."""

    def __init__(self, url: str, system: str = SYSTEM):
        self.url, self.system = url.rstrip("/"), system

    def __call__(self, question: str, paths: list[str], times_ms: list[int]) -> tuple[dict, dict]:
        import base64
        import subprocess
        import urllib.request

        content = []
        for p in paths:
            b64 = base64.b64encode(Path(p).read_bytes()).decode()
            if p.endswith(".mp4"):
                content.append({"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + b64}})
            else:
                content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}})
        if paths and paths[0].endswith(".mp4"):
            note = VIDEO_NOTE.format(times_ms)
        elif paths and "/frames/" in paths[0]:
            note = FRAMES_NOTE.format(times_ms)
        else:
            note = f"\n칸들의 영상 안 시각(ms): {times_ms}" if times_ms else ""
        content.append({"type": "text", "text": f"질문: {question}{note}"})
        body = {"messages": [{"role": "system", "content": self.system + JSON_NOTE},
                             {"role": "user", "content": content}],
                "temperature": 0, "max_tokens": 256, "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema", "json_schema": {"name": "judgment", "schema": SCHEMA}}}
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.loads(r.read())
        sec = time.time() - t0
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              check=False, capture_output=True, text=True).stdout.split()
        u = out.get("usage", {})
        info = {"in_tokens": u.get("prompt_tokens", 0), "out_tokens": u.get("completion_tokens", 0),
                "sec": round(sec, 2), "vram_gb": round(int(used[0]) / 1024, 2) if used else 0.0}
        return parse(out["choices"][0]["message"]["content"] or ""), info


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        d = json.loads(m[0]) if m else {}
    except json.JSONDecodeError:
        d = {}
    ans = d.get("answer") if d.get("answer") in ("yes", "no", "unsure") else "error"
    return {"answer": ans, "reason": d.get("reason", text[:300])}


# --- 장면 고르기 ---


def meva_items() -> list[dict]:
    """양성(행동마다 N_POS)과 음성(N_NEG, 두 질문 모두 묻는다). 매번 같은 장면이 나오게 시드를 고정한다."""
    rng = random.Random(SEED)
    pos, neg_pool = {k: [] for k in QUESTIONS}, []
    for clip in meva_acts.clips():
        acts = meva_acts.load_acts(clip)
        tracks = {t.id: t for t in meva_acts.person_tracks(clip)}
        busy: dict[str, list] = {}  # 트랙 → 손 행동 구간(앞뒤 2초)
        for a in acts:
            if a.name in HANDS:
                for tid in a.tracks:
                    busy.setdefault(tid, []).append((a.start_ms - 2000, a.end_ms + 2000))
        for a in acts:
            if a.name in QUESTIONS and a.tracks:
                tid = max(a.tracks, key=lambda t: tracks[t].end_ms - tracks[t].start_ms)
                s, e = a.start_ms - PAD_MS, a.end_ms + PAD_MS
                if e - s < MIN_LEN_MS:
                    c = (s + e) / 2
                    s, e = c - MIN_LEN_MS / 2, c + MIN_LEN_MS / 2
                pos[a.name].append({"clip": clip, "track": tid, "start_ms": max(0.0, s), "end_ms": e})
        for tid, t in tracks.items():
            if not t.moved or t.end_ms - t.start_ms < 3000:
                continue
            for s in range(int(t.start_ms), int(t.end_ms - 2500), 2500):
                if not any(s < b and s + 2500 > a for a, b in busy.get(tid, [])):
                    neg_pool.append({"clip": clip, "track": tid, "start_ms": float(s), "end_ms": s + 2500.0})
    items = []
    for name, xs in pos.items():
        for x in rng.sample(xs, min(N_POS, len(xs))):
            items.append(x | {"set": "pos", "act": name, "question": QUESTIONS[name]})
    for x in rng.sample(neg_pool, min(N_NEG, len(neg_pool))):
        for name, q in QUESTIONS.items():
            items.append(x | {"set": "neg", "act": name, "question": q})
    return items


def meva_photos(item: dict, cache: dict) -> list[photos.Photo]:
    clip = item["clip"]
    if clip not in cache:
        cache[clip] = ({t.id: t.boxes for t in meva_acts.person_tracks(clip)},
                       photos.probe(photos.source_of(clip)))
    boxes, (size, dur) = cache[clip]
    tb = boxes[item["track"]]
    near = [b for b in tb if item["start_ms"] - 1000 <= b[0] <= item["end_ms"] + 1000] or \
        [min(tb, key=lambda b: abs(b[0] - item["start_ms"]))]
    box = (min(b[1] for b in near), min(b[2] for b in near), max(b[3] for b in near), max(b[4] for b in near))
    # 트랙 박스가 1초 넘게 빈 칸은 장면 상자(구간 동안 박스를 합친 것)로 자른다
    sc = Scene(clip, item["start_ms"], item["end_ms"], box=box, track=item["track"], source="meva")
    ps = photos.plan(sc, STEP_MS, 0.0, "crop", tb, MAX_SHOTS, dur, size, OUT / "photos")
    photos.make(ps)
    return ps


def _squares(ps: list[photos.Photo], side: int) -> list:
    """judge 사진과 같은 칸(시각·박스)을 잘라 검은 여백으로 정사각형(side×side, BGR)을 만든다."""
    import cv2
    import numpy as np

    from cctv.track import crop

    shots = [sh for p in ps for sh in p.shots]
    frames = photos.read_frames(photos.source_of(ps[0].video), [sh.ms for sh in shots])
    out = []
    for sh in shots:
        c = crop(frames[sh.ms], sh.box, photos.CROP_SCALE)
        h, wd = c.shape[:2]
        n = max(h, wd)
        sq = np.zeros((n, n, 3), c.dtype)
        sq[(n - h) // 2:(n - h) // 2 + h, (n - wd) // 2:(n - wd) // 2 + wd] = c
        out.append(cv2.resize(sq, (side, side), interpolation=cv2.INTER_AREA if n > side else cv2.INTER_LINEAR))
    return out


def meva_video(ps: list[photos.Photo], side: int) -> str:
    """칸들을 초당 2프레임 mp4 하나로 만든다."""
    import cv2

    out = OUT / "videos" / ps[0].video / f"{ps[0].scene}-{side}.mp4"
    if out.exists():
        return str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.mp4")
    w = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (side, side))
    for sq in _squares(ps, side):
        w.write(sq)
    w.release()
    tmp.rename(out)
    return str(out)


def meva_frames(ps: list[photos.Photo], side: int) -> list[str]:
    """칸들을 프레임 사진(JPEG) 여러 장으로 만든다. 영상과 같은 자르기·크기."""
    import cv2

    d = OUT / "frames" / ps[0].video / f"{ps[0].scene}-{side}"
    n = sum(len(p.shots) for p in ps)
    paths = [str(d / f"{i:02d}.jpg") for i in range(n)]
    if all(Path(x).exists() for x in paths):
        return paths
    d.mkdir(parents=True, exist_ok=True)
    for x, sq in zip(paths, _squares(ps, side), strict=True):
        cv2.imwrite(x, sq, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return paths


def web4_items() -> list[dict]:
    v = json.loads(Path("outputs/finder/web-4/view.json").read_text())["verdicts"]
    return [{"set": "web4", "scene": x["scene_id"], "question": x["question"], "terra": x["answer"],
             "photos": x["photos"]} for x in v if all(Path(p).exists() for p in x["photos"])]


def run(kind: str, judge, out: Path, video_side: int = 0, frames_side: int = 0) -> None:
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines()}
    items = meva_items() if kind == "meva" else web4_items()
    cache: dict = {}
    with out.open("a") as f:
        for i, it in enumerate(items):
            iid = json.dumps([it.get("clip") or it.get("scene"), it.get("track"), it.get("start_ms"), it["question"]],
                             ensure_ascii=False)
            if iid in done:
                continue
            if kind == "meva":
                ps = meva_photos(it, cache)
                paths, ms = [p.path for p in ps], [round(s.ms) for p in ps for s in p.shots]
                if video_side:
                    paths = [meva_video(ps, video_side)]
                elif frames_side:
                    paths = meva_frames(ps, frames_side)
            else:
                paths, ms = it["photos"], []  # web-4 칸 시각은 사진 위 글자로만 남아 있다
            ans, info = judge(it["question"], paths, ms)
            row = {"id": iid, **{k: v for k, v in it.items() if k != "photos"}, "photos": paths, **ans, **info}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i + 1}/{len(items)} {it['set']} {it.get('act', it.get('terra'))} → {ans['answer']} "
                  f"({info['sec']}s, {info['in_tokens']}tok, {info['vram_gb']}GB)", flush=True)


def report(d: Path) -> None:
    for p in sorted(d.glob("*.jsonl")):
        name = p.stem
        rows = [json.loads(line) for line in p.read_text().splitlines()]
        print(f"\n== {name} ({len(rows)}건, 평균 {sum(r['sec'] for r in rows) / len(rows):.1f}초, "
              f"최대 VRAM {max(r['vram_gb'] for r in rows)}GB)")
        if name.startswith("meva"):
            for act in QUESTIONS:
                for s in ("pos", "neg"):
                    xs = [r for r in rows if r["act"] == act and r["set"] == s]
                    c = Counter(r["answer"] for r in xs)
                    n = len(xs) or 1
                    print(f"{act:26} {s}: {len(xs):3d}  yes {c['yes']:3d}  unsure {c['unsure']:3d}  "
                          f"no {c['no']:3d} ({c['no'] / n:.0%})  error {c['error']}")
        else:
            c = Counter((r["terra"], r["answer"]) for r in rows)
            for t in ("no", "unsure"):
                xs = {a: c[(t, a)] for a in ("yes", "unsure", "no", "error")}
                print(f"terra {t:6}: 로컬 {xs}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["meva", "web4", "report"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--system", choices=list(SYSTEMS), default="new",
                    help="old: web-4 때 terra가 받은 지시문. 결과 파일 이름에 _oldsys가 붙는다")
    ap.add_argument("--llama-url", default=None,
                    help="llama.cpp 서버 주소. 주면 --model은 결과 폴더 이름으로만 쓴다")
    ap.add_argument("--video", type=int, default=0, metavar="SIDE",
                    help="meva만: 격자 사진 대신 칸들을 SIDE×SIDE 영상(mp4)으로 넣는다(llama.cpp 서버에서만)")
    ap.add_argument("--frames", type=int, default=0, metavar="SIDE",
                    help="meva만: 격자 사진 대신 칸들을 SIDE×SIDE 사진 여러 장으로 넣는다(영상과 같은 자르기)")
    ap.add_argument("--tag", default="", help="결과 파일 이름 끝에 붙일 말(예: 서버 이미지 토큰 설정)")
    args = ap.parse_args()
    d = OUT / args.model.split("/")[-1]
    d.mkdir(parents=True, exist_ok=True)
    if args.kind == "report":
        report(d)
        return
    if args.video and (args.kind != "meva" or not args.llama_url):
        raise SystemExit("--video는 meva와 --llama-url을 함께 쓸 때만 된다")
    if args.frames and args.kind != "meva":
        raise SystemExit("--frames는 meva에서만 된다")
    suffix = ("_oldsys" if args.system == "old" else "") + (f"_video{args.video}" if args.video else "") + \
        (f"_frames{args.frames}" if args.frames else "") + (f"_{args.tag}" if args.tag else "")
    system = SYSTEMS[args.system]
    judge = (LlamaJudge(args.llama_url, system) if args.llama_url
             else LocalJudge(args.model, args.revision, system=system))
    run(args.kind, judge, d / f"{args.kind}{suffix}.jsonl", args.video, args.frames)


if __name__ == "__main__":
    main()
