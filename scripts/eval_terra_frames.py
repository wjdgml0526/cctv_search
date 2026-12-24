"""terra 판단: 격자 사진과 프레임 사진(320) 비교. MEVA 사전 판단 시험(eval_prejudge)의 장면 일부로 돈을 적게 쓴다.

장면: eval_prejudge.meva_items()에서 양성 행동마다 앞 50개, 음성 앞 50개(두 질문 모두) = 200건. 같은 장면을
격자 사진(지금 judge와 같다)과 프레임 사진 320×320 여러 장으로 각각 판단한다(400회).
실제 judge 코드(Judge, OpenAIJudge, 판단자 지시문, 비용 장부)를 그대로 쓴다. 비용은 장부(data/cost.sqlite)에
검색 번호 eval-terra-frames로 적고, 한도(기본 1000원)에 걸리면 남은 장면은 보내지 않는다.

실행(프로젝트 폴더에서, 프로젝트 가상환경. 사진은 eval_prejudge가 이미 만들어 둔 것을 쓴다):
    uv run --env-file .env python -m scripts.eval_terra_frames
    PYTHONPATH=. ~/venvs/cctv-eval/bin/python scripts/eval_prejudge.py report --model gpt-6.1-terra
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cctv.finder.cost import Ledger, OverBudget
from cctv.finder.judge import MODEL, Answers, Judge, OpenAIJudge
from cctv.finder.photos import Photo, Scene, Shot
from scripts import eval_prejudge as ep

SEARCH_ID = "eval-terra-frames"
N_POS, N_NEG = 50, 50
SIDE = 320
FRAMES_HINT = "\n(격자 사진 대신 프레임을 한 장씩 시간 순서로 준다. 사진 한 장이 칸 하나이고, 가운데가 볼 대상이다.)"
OUT = ep.OUT / MODEL


def subset() -> list[dict]:
    items = ep.meva_items()
    out, seen_neg = [], []
    for act in ep.QUESTIONS:
        out += [x for x in items if x["set"] == "pos" and x["act"] == act][:N_POS]
    for x in items:  # 음성은 같은 장면이 두 질문으로 두 번 들어 있다. 장면 기준으로 앞 N_NEG개
        if x["set"] == "neg":
            k = (x["clip"], x["track"], x["start_ms"])
            if k not in seen_neg:
                seen_neg.append(k)
    keep = set(seen_neg[:N_NEG])
    out += [x for x in items if x["set"] == "neg" and (x["clip"], x["track"], x["start_ms"]) in keep]
    return out


def frame_photos(ps: list[Photo]) -> list[Photo]:
    """프레임 JPEG마다 칸 하나짜리 Photo(시각은 judge 시각 안내에 쓰인다)."""
    shots = [sh for p in ps for sh in p.shots]
    paths = ep.meva_frames(ps, SIDE)
    return [Photo(x, ps[0].video, ps[0].scene, (Shot(sh.ms, sh.box),), (SIDE, SIDE), (1, 1))
            for x, sh in zip(paths, shots, strict=True)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-krw", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(Path(os.environ.get("CCTV_COST_DB", "data/cost.sqlite")))
    ledger.open_search(SEARCH_ID, args.limit_krw)
    judge = Judge(SEARCH_ID, OpenAIJudge(), ledger, Answers(OUT / "answers.sqlite"))
    items = subset()
    cache: dict = {}
    jobs = []
    for it in items:
        ps = ep.meva_photos(it, cache)
        jobs.append((it, "grid", ps, it["question"]))
        jobs.append((it, "frames", frame_photos(ps), it["question"] + FRAMES_HINT))
    files = {"grid": (OUT / "meva_sub200.jsonl").open("a"), "frames": (OUT / f"meva_sub200_frames{SIDE}.jsonl").open("a")}
    stopped = False

    def work(job):
        nonlocal stopped
        it, kind, ps, q = job
        if stopped:
            return None
        sc = Scene(it["clip"], it["start_ms"], it["end_ms"], track=it["track"], source="meva")
        t0 = time.time()
        try:
            v = judge.one(sc, ps, q)
        except OverBudget:
            stopped = True
            return None
        return it, kind, ps, v, time.time() - t0

    # 같은 장면의 두 방식이 이어서 나가게 순서대로 낸다(한도에 걸려도 짝이 덜 깨진다)
    with ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(work, jobs)):
            if r is None:
                continue
            it, kind, ps, v, sec = r
            iid = json.dumps([it["clip"], it["track"], it["start_ms"], it["question"]], ensure_ascii=False)
            row = {"id": iid, **it, "photos": [p.path for p in ps], "answer": v.answer, "reason": v.reason,
                   "cached": v.cached, "sec": round(sec, 2), "vram_gb": 0, "in_tokens": 0}
            files[kind].write(json.dumps(row, ensure_ascii=False) + "\n")
            files[kind].flush()
            print(f"{i + 1}/{len(jobs)} {kind} {it['set']} {it['act']} → {v.answer}", flush=True)
    for f in files.values():
        f.close()
    s = ledger.summary(SEARCH_ID)
    print(json.dumps(s, ensure_ascii=False, default=str))
    if stopped:
        print("한도에 걸려 멈췄다")


if __name__ == "__main__":
    main()
