"""프롬프트로 트랙을 검색해 결과 JSON을 저장한다. vLLM 서버가 떠 있어야 한다.

실행(프로젝트 폴더에서):
    uv run python -m scripts.search_run "무거운 물건을 들고 가는 사람" --tracks cache/tracks/2018-*.json
    # OpenAI(대상·조건 판단, 0~100 점수):
    uv run --env-file .env python -m scripts.search_run "..." --tracks ... --model gpt-6.1-terra

판단 하나가 끝날 때마다 한 줄씩 출력하고 `<결과>.jsonl`에 덧붙인다.
끝나면 점수 순으로 정렬한 `<결과>.json`을 저장한다.
상위 결과를 격자 이미지와 함께 보는 `<결과>.md`도 만든다(VSCode 마크다운 미리보기로 본다).
"""

import argparse
import json
import threading
import time
from pathlib import Path

from cctv.llm import LLM, OPENAI
from cctv.search import result_path, save_markdown, save_result, search
from cctv.track import load_tracks


def _mmss(ms: float) -> str:
    s = int(ms // 1000)
    return f"{s // 60:02d}:{s % 60:02d}"


def progress_printer(log: Path):
    """판단 하나가 끝날 때마다 한 줄 출력하고 log(.jsonl)에 덧붙이는 함수를 만든다."""
    lock = threading.Lock()
    done = 0

    def on_result(r: dict) -> None:
        nonlocal done
        with lock:
            done += 1
            with log.open("a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            p = "error" if r["p_match"] is None else f"p={r['p_match']:.2f}"
            tail = r.get("error") or r["reason"]
            print(
                f"  [{done}] {p} {r['cls']} {_mmss(r['start_ms'])} {r['track_id']}"
                + (f" | {tail}" if tail else ""),
                flush=True,
            )

    return on_result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="+")
    ap.add_argument("--tracks", type=Path, nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget", type=int, default=300, help="점수를 매길 트랙 수, 0이면 모두")
    ap.add_argument("--threshold", type=float, default=0.5, help="이 점수 이상이면 match(이유는 모델이 yes로 답할 때 함께 받는다)")
    ap.add_argument("--md-top", type=int, default=30, help=".md에 넣을 점수 상위 트랙 수")
    ap.add_argument("--widen", choices=("if-none", "never", "always"), default="if-none",
                    help="if-none: targets 클래스 먼저, match가 없을 때만 나머지 / never: targets만 / always: 모두")
    ap.add_argument("--model", help="OpenAI 모델 이름(예: gpt-6.1-terra). 주면 대상·조건 판단(0~100 점수)")
    args = ap.parse_args()

    tracks = [t for f in args.tracks for t in load_tracks(f)]
    llm = LLM(OPENAI, args.model) if args.model else LLM()
    for prompt in args.prompt:
        t0 = time.perf_counter()
        path = result_path(prompt)
        print(f"[{prompt}]", flush=True)
        res = search(
            llm,
            prompt,
            tracks,
            workers=args.workers,
            budget=args.budget,
            threshold=args.threshold,
            on_result=progress_printer(path.with_suffix(".jsonl")),
            widen=args.widen,
            judge_mode="attr" if args.model else "yesno",
        )
        save_result(res, path)
        md = save_markdown(res, path, args.md_top)
        rs = res["results"]
        pos = sum(bool(r["match"]) for r in rs)
        err = sum(bool(r.get("error")) for r in rs)
        low = sum(r.get("yn_mass", 1.0) < 0.5 for r in rs if r["p_match"] is not None)
        print(f"  질의 {res['query']}")
        print(
            f"  후보 {res['candidates']}개 중 {len(rs)}개 판단, match(p≥{args.threshold}) {pos}개, "
            f"error {err}개, yes/no 밖 답 {low}개, {time.perf_counter() - t0:.0f}초"
        )
        print(f"  남은 후보: targets 클래스 {res['left']['target']}개, 그 밖 {res['left']['other']}개 (넓히기 {res['widen']}, {res['stages']}단계까지 봄)")
        if res.get("usage"):
            u = res["usage"]
            print(
                f"  사용량: 호출 {u['calls']}회, 입력 {u['prompt_tokens']:,}토큰, "
                f"출력 {u['completion_tokens']:,}토큰(추론 {u['reasoning_tokens']:,})"
            )
        print(f"  → {path}")
        print(f"  → {md}")


if __name__ == "__main__":
    main()
