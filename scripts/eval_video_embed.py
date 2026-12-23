"""영상-글 임베딩 시험: 짧은 구간을 통째로 임베딩하는 모델이 지금의 SigLIP 2(사진 한 장)보다 행동을 잘 찾는지 잰다.

후보: MEVA 10개 영상의 우리 사람 트랙(cache/candidates)을 2초 창으로 자른 것(창마다 트랙 박스를 따라 자른 사진 16장).
정답: 그 트랙이 MEVA 행동과 맞고(meva_acts), 창이 행동 구간과 겹치면 그 행동의 정답 창이다.
모델:
- siglip_mean / siglip_max: 지금 색인과 같은 SigLIP 2. 창의 4장(0.5초 간격)을 따로 임베딩해 평균 / 글과의 최대 유사도.
- clipstral: Mistral Multimodal Embed. 16장을 한 클립으로.
- qwen_emb: Qwen3-VL-Embedding-2B. 8장을 한 영상으로.
지표: 행동 문장마다 AP와, 행동(정답 구간) 중 상위 k개 창 안에 하나라도 든 비율(R@k).

실행(프로젝트 폴더에서, 시험용 가상환경):
    PYTHONPATH=. ~/venvs/cctv-eval/bin/python scripts/eval_video_embed.py embed   # 창 임베딩(영상마다 저장, 이어 하기)
    PYTHONPATH=. ~/venvs/cctv-eval/bin/python scripts/eval_video_embed.py report
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from cctv.finder import photos
from cctv.finder.photos import box_at
from cctv.track import crop
from scripts import meva_acts
from scripts.meva_eval import average_precision

OUT = Path("outputs/eval/video_embed")
WIN_MS, STEP_MS, N_FRAMES = 2000.0, 2000.0, 16
CROP_SCALE = 1.5
MAX_SIDE = 320
BATCH = 16

SIGLIP = ("google/siglip2-so400m-patch14-384", None)
CLIPSTRAL = ("mistralai/mistral-multimodal-embed-1B", "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff")
QWEN_EMB = ("Qwen/Qwen3-VL-Embedding-2B", "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda")

QUERIES = {
    "person_picks_up_object": "a person picking up an object",
    "person_puts_down_object": "a person putting down an object",
    "person_carries_heavy_object": "a person carrying a heavy object",
    "person_transfers_object": "a person handing an object to another person",
    "person_opens_facility_door": "a person opening a door",
    "person_enters_vehicle": "a person getting into a car",
    "person_exits_vehicle": "a person getting out of a car",
    "person_rides_bicycle": "a person riding a bicycle",
    "person_talks_on_phone": "a person talking on a phone",
    "person_texts_on_phone": "a person texting on a phone",
    "person_sits_down": "a person sitting down",
}
QWEN_QUERY_INSTRUCTION = "Retrieve videos relevant to the user's query."


# --- 모델 ---


class Siglip:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.m = AutoModel.from_pretrained(SIGLIP[0], dtype=torch.float16).to("cuda").eval()
        self.p = AutoProcessor.from_pretrained(SIGLIP[0])

    def _unit(self, f):
        if not isinstance(f, self.torch.Tensor):
            f = f.pooler_output
        return self.torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()

    def clips(self, clips: list[list[np.ndarray]]) -> np.ndarray:
        """(창 수, 4, D): 창마다 0.5초 간격 4장."""
        imgs = [c[i] for c in clips for i in range(0, N_FRAMES, N_FRAMES // 4)]
        with self.torch.no_grad():
            x = self.p(images=imgs, return_tensors="pt")["pixel_values"].to("cuda", self.torch.float16)
            f = self._unit(self.m.get_image_features(pixel_values=x))
        return f.reshape(len(clips), 4, -1)

    def texts(self, ts: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            t = self.p(text=ts, padding="max_length", max_length=64, return_tensors="pt")
            return self._unit(self.m.get_text_features(**{k: v.to("cuda") for k, v in t.items()}))


class Clipstral:
    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        self.torch = torch
        name, rev = CLIPSTRAL
        self.m = AutoModel.from_pretrained(name, revision=rev, trust_remote_code=True,
                                           dtype=torch.bfloat16).eval().to("cuda")
        self.tok = AutoTokenizer.from_pretrained(name, revision=rev, trust_remote_code=True)
        self.vp = AutoImageProcessor.from_pretrained(name, revision=rev, trust_remote_code=True, size=224)

    def clips(self, clips: list[list[np.ndarray]]) -> np.ndarray:
        from PIL import Image

        vids = []
        for c in clips:
            fr = self.vp([Image.fromarray(x) for x in c])["pixel_values"]
            vids.append(self.torch.stack(fr).to("cuda", self.torch.bfloat16))
        with self.torch.inference_mode():
            return self.m.get_video_features(vids).float().cpu().numpy()

    def texts(self, ts: list[str]) -> np.ndarray:
        tok = self.tok(ts, padding=True, return_tensors="pt")
        with self.torch.inference_mode():
            return self.m.get_text_features(tok.input_ids.to("cuda"), tok.attention_mask.to("cuda")).float().cpu().numpy()


class QwenEmb:
    def __init__(self):
        import torch
        from huggingface_hub import snapshot_download

        name, rev = QWEN_EMB
        snap = snapshot_download(name, revision=rev)
        sys.path.insert(0, str(Path(snap) / "scripts"))
        # 모델 레포의 스크립트(리비전 고정, 읽어 봄)
        from qwen3_vl_embedding import Qwen3VLEmbedder

        self.e = Qwen3VLEmbedder(snap, num_frames=8, max_frames=8, dtype=torch.bfloat16)

    def clips(self, clips: list[list[np.ndarray]]) -> np.ndarray:
        from PIL import Image

        inp = [{"video": [Image.fromarray(x) for x in c[::2]]} for c in clips]
        return self.e.process(inp).float().cpu().numpy()

    def texts(self, ts: list[str]) -> np.ndarray:
        return self.e.process([{"text": t, "instruction": QWEN_QUERY_INSTRUCTION} for t in ts]).float().cpu().numpy()


MODELS = {"siglip": Siglip, "clipstral": Clipstral, "qwen_emb": QwenEmb}


# --- 창 만들기 ---


def windows(clip: str) -> list[dict]:
    out = []
    for t in meva_acts.person_tracks(clip):
        s = t.start_ms
        while s + WIN_MS <= t.end_ms + 1:
            ts = [s + i * WIN_MS / N_FRAMES for i in range(N_FRAMES)]
            bs = [box_at(t.boxes, x, 600) for x in ts]
            if sum(b is not None for b in bs) >= N_FRAMES // 2:
                last = None
                for i, b in enumerate(bs):  # 박스가 빈 칸은 가까운 칸 박스로 채운다
                    bs[i] = b or last or next(x for x in bs if x)
                    last = bs[i]
                out.append({"track": t.id, "start_ms": s, "end_ms": s + WIN_MS, "times": ts, "boxes": bs})
            s += STEP_MS
    return out


def shrink(img: np.ndarray) -> np.ndarray:
    """검은 여백으로 정사각형을 만든 뒤 MAX_SIDE로 맞춘다. 창 안 16장의 크기가 같아야 클립으로 묶인다."""
    h, w = img.shape[:2]
    side = max(h, w)
    sq = np.zeros((side, side, 3), img.dtype)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = img
    sq = cv2.resize(sq, (MAX_SIDE, MAX_SIDE), interpolation=cv2.INTER_AREA if side > MAX_SIDE else cv2.INTER_LINEAR)
    return cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)


def embed_clip(clip: str, models: dict, out: Path) -> None:
    wins = windows(clip)
    need: dict[int, list[tuple[int, int]]] = {}  # 프레임 번호 → (창, 칸)
    src = photos.source_of(clip)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    for wi, w in enumerate(wins):
        for k, ms in enumerate(w["times"]):
            need.setdefault(round(ms * fps / 1000), []).append((wi, k))
    got: dict[int, list] = {}
    feats = {n: [] for n in models}
    order: list[int] = []
    ready: list[int] = []

    def flush():
        if not ready:
            return
        cl = [got.pop(i) for i in ready]
        for n, m in models.items():
            feats[n].append(m.clips(cl))
        order.extend(ready)
        ready.clear()

    idx, last = 0, max(need) if need else -1
    while idx <= last:
        ok, frame = cap.read()
        if not ok:
            break
        for wi, k in need.get(idx, []):
            got.setdefault(wi, [None] * N_FRAMES)[k] = shrink(crop(frame, wins[wi]["boxes"][k], CROP_SCALE))
            if all(x is not None for x in got[wi]):
                ready.append(wi)
                if len(ready) >= BATCH:
                    flush()
        idx += 1
    cap.release()
    flush()
    meta = [{k: wins[i][k] for k in ("track", "start_ms", "end_ms")} for i in order]
    np.savez(out / f"{clip}.npz", **{n: np.concatenate(v) for n, v in feats.items() if v})
    (out / f"{clip}.json").write_text(json.dumps(meta))


def embed(names: list[str]) -> None:
    out = OUT / "windows"
    out.mkdir(parents=True, exist_ok=True)
    models = {n: MODELS[n]() for n in names}
    texts = {n: m.texts(list(QUERIES.values())) for n, m in models.items()}
    np.savez(OUT / "texts.npz", **texts)
    for clip in meva_acts.clips():
        if (out / f"{clip}.json").exists():
            continue
        t0 = time.time()
        embed_clip(clip, models, out)
        print(f"{clip}: {len(json.loads((out / f'{clip}.json').read_text()))}창, {time.time() - t0:.0f}초", flush=True)


# --- 지표 ---


def report() -> None:
    texts = np.load(OUT / "texts.npz")
    names = list(QUERIES)
    rows, feats = [], {}
    acts = []
    for clip in meva_acts.clips():
        p = OUT / "windows" / f"{clip}.json"
        if not p.exists():
            continue
        meta = json.loads(p.read_text())
        z = np.load(OUT / "windows" / f"{clip}.npz")
        for n in z.files:
            feats.setdefault(n, []).append(z[n])
        rows += [m | {"clip": clip} for m in meta]
        acts += [a for a in meva_acts.load_acts(clip, set(names)) if a.tracks]
    feats = {n: np.concatenate(v) for n, v in feats.items()}
    # 창 → 맞는 행동 번호들
    by_track: dict[str, list[int]] = {}
    for ai, a in enumerate(acts):
        for t in a.tracks:
            by_track.setdefault(t, []).append(ai)
    hits = [[ai for ai in by_track.get(r["track"], []) if r["start_ms"] < acts[ai].end_ms and r["end_ms"] > acts[ai].start_ms]
            for r in rows]
    print(f"창 {len(rows)}개, 정답 행동 {len(acts)}개(사람 트랙이 맞는 것만)")
    variants = []
    for n in feats:
        if n == "siglip":
            variants += [("siglip_mean", n, "mean"), ("siglip_max", n, "max")]
        else:
            variants.append((n, n, None))
    ks = (50, 200, 500)
    head = f"{'행동':28} {'정답':>4} " + " ".join(f"{v[0]:>22}" for v in variants)
    print("\nAP / R@50 / R@200 / R@500\n" + head)
    summary = {v[0]: [] for v in variants}
    for qi, name in enumerate(names):
        mine = [ai for ai, a in enumerate(acts) if a.name == name]
        if not mine:
            continue
        cells = []
        for label, n, how in variants:
            f, t = feats[n], texts[n][qi]
            if how == "mean":
                v = f.mean(1)
                s = (v / np.linalg.norm(v, axis=1, keepdims=True)) @ t
            elif how == "max":
                s = (f @ t).max(1)
            else:
                s = f @ t
            pos = [any(acts[ai].name == name for ai in h) for h in hits]
            ap = average_precision(list(zip(s.tolist(), pos)))
            rank = np.argsort(-s)
            rec = []
            for k in ks:
                top = {ai for i in rank[:k] for ai in hits[i] if acts[ai].name == name}
                rec.append(len(top) / len(mine))
            summary[label].append([ap, *rec])
            cells.append(f"{ap:.2f}/{rec[0]:.2f}/{rec[1]:.2f}/{rec[2]:.2f}")
        print(f"{name:28} {len(mine):4d} " + " ".join(f"{c:>22}" for c in cells))
    print(f"{'평균':28} {'':4} " + " ".join(
        f"{'/'.join(f'{x:.2f}' for x in np.mean(summary[v[0]], 0)):>22}" for v in variants))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["embed", "report"])
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    args = ap.parse_args()
    if args.kind == "embed":
        embed(args.models)
    else:
        report()


if __name__ == "__main__":
    main()
