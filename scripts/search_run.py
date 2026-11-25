"""프롬프트로 트랙을 검색해 결과 JSON을 저장한다. vLLM 서버가 떠 있어야 한다.

실행(프로젝트 폴더에서):
    uv run python -m scripts.search_run "무거운 물건을 들고 가는 사람" --tracks cache/tracks/2018-*.json
"""

import argparse
import time
from collections import Counter
from pathlib import Path

from cctv.llm import LLM
from cctv.search import save_result, search
from cctv.track import load_tracks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="+")
    ap.add_argument("--tracks", type=Path, nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    tracks = [t for f in args.tracks for t in load_tracks(f)]
    llm = LLM()
    for prompt in args.prompt:
        t0 = time.perf_counter()
        res = search(llm, prompt, tracks, workers=args.workers)
        path = save_result(res)
        rs = res["results"]
        pos = [r for r in rs if r["match"]]
        err = [r for r in rs if r.get("error")]
        conf = Counter(round(r["confidence"], 1) for r in rs if r["confidence"] is not None)
        print(f"[{prompt}] {res['query']}")
        print(
            f"  판단 {len(rs)}개, match=true {len(pos)}개, error {len(err)}개, "
            f"{time.perf_counter() - t0:.0f}초, confidence 분포 {dict(sorted(conf.items()))}"
        )
        print(f"  → {path}")


if __name__ == "__main__":
    main()
