"""프롬프트로 트랙을 검색해 결과 JSON을 저장한다. vLLM 서버가 떠 있어야 한다.

실행(프로젝트 폴더에서):
    uv run python -m scripts.search_run "무거운 물건을 들고 가는 사람" --tracks cache/tracks/2018-*.json
    # OpenAI(대상·조건 판단, 0~100 점수):
    uv run --env-file .env python -m scripts.search_run "..." --tracks ... --model gpt-6.1-terra
    # 정렬 검색(terra가 조건·가중치·구역을 한 번 답하고 점수 높은 후보부터 판단):
    uv run --env-file .env python -m scripts.search_run "..." --tracks ... --model gpt-6.1-terra --rank --zones cache/zones_terra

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


def run_batch(state_path: Path, tracks, md_top: int) -> None:
    from openai import OpenAI

    from cctv.ask import ask
    from cctv.batch import BatchRun, prepare_of, writer

    state = json.loads(state_path.read_text())
    out = Path(str(state_path).removesuffix(".batch.json") + ".json")
    st = BatchRun(OpenAI(), state, state_path, ask, limit=state["limit"], prepare=prepare_of(state, tracks)).run(writer(tracks, out, md_top))
    u = st["usage"]["batch"]
    print(f"[{st['prompt']}] 끝: {st['status']}, {len(st['answers'])}장 판단, "
          f"Batch 입력 {u['prompt_tokens']:,}·출력 {u['completion_tokens']:,}토큰 → {out.with_suffix('.md')}", flush=True)


def run_agent_search(state_path: Path, tracks, md_top: int) -> None:
    from openai import OpenAI

    from cctv.agent import AgentSearch, Finder, make_chat, run_agent
    from cctv.ask import ask
    from cctv.batch import BatchRun, writer
    from cctv.live import LiveRun

    state = json.loads(state_path.read_text())
    base = str(state_path).removesuffix(".batch.json").removesuffix(".state.json")
    live = state.get("judge") == "live"  # 표시가 없으면 예전 Batch 검색이다
    out, zones_dir = Path(base + ".json"), Path(state["zones_dir"] or ".")
    zone_files, camera_of = {}, {}
    if state["zones_dir"]:
        from cctv.search import video_of
        from cctv.zones import load_zone_maps

        camera_of, zone_files = load_zone_maps(zones_dir, {video_of(t.id) for t in tracks})
    # 표시가 없으면 예전 검색이라 미리 만든 격자로 이어 간다
    finder = Finder(tracks, zone_files, camera_of, sheets=state.get("photos") == "sheet")
    run = (LiveRun if live else BatchRun)(OpenAI(), state, state_path, ask, limit=state["limit"], prepare=finder.prepare)
    search_ = AgentSearch(
        make_chat(state["model"]), LLM(OPENAI, state["model"]), finder, run, writer(tracks, out, md_top), zones_dir,
    )
    st = run_agent(search_, Path(base + ".sqlite"), ask)
    p, b = st["usage"]["plan"], st["usage"][run.usage_key]
    print(f"[{st['prompt']}] 끝: {st['status']}, {len(st['answers'])}장 판단, 에이전트 호출 {p['calls']}회 "
          f"(입력 {p['prompt_tokens']:,}·출력 {p['completion_tokens']:,}토큰), "
          f"{'일반 API' if live else 'Batch'} 입력 {b['prompt_tokens']:,}·출력 {b['completion_tokens']:,}토큰 → {out.with_suffix('.md')}", flush=True)


def run_rank_search(state_path: Path, tracks, md_top: int) -> None:
    from openai import OpenAI

    from cctv.agent import Finder, RankSearch, run_rank
    from cctv.ask import ask
    from cctv.batch import writer
    from cctv.live import LiveRun

    state = json.loads(state_path.read_text())
    base = str(state_path).removesuffix(".state.json")
    out, zones_dir = Path(base + ".json"), Path(state["zones_dir"] or ".")
    zone_files, camera_of = {}, {}
    if state["zones_dir"]:
        from cctv.search import video_of
        from cctv.zones import load_zone_maps

        camera_of, zone_files = load_zone_maps(zones_dir, {video_of(t.id) for t in tracks})
    finder = Finder(tracks, zone_files, camera_of, sheets=True)
    run = LiveRun(OpenAI(), state, state_path, ask, limit=state["limit"], prepare=finder.prepare)
    from cctv.clip_rank import ClipRanker

    search_ = RankSearch(
        LLM(OPENAI, state["model"]), finder, run, writer(tracks, out, md_top), zones_dir, clip=ClipRanker(),
    )
    st = run_rank(search_, Path(base + ".sqlite"), ask)
    p, b = st["usage"]["plan"], st["usage"][run.usage_key]
    print(f"[{st['prompt']}] 끝: {st['status']}, {len(st['answers'])}장 판단, 조건 받기 {p['calls']}회 "
          f"(입력 {p['prompt_tokens']:,}·출력 {p['completion_tokens']:,}토큰), "
          f"일반 API 입력 {b['prompt_tokens']:,}·출력 {b['completion_tokens']:,}토큰 → {out.with_suffix('.md')}", flush=True)


def start_rank(args, tracks) -> None:
    from cctv.agent import new_rank_state
    from cctv.batch import save_state

    for prompt in args.prompt:
        state = new_rank_state(prompt, args.model, args.threshold)
        state |= {"tracks_files": [str(f) for f in args.tracks], "limit": args.limit,
                  "zones_dir": str(args.zones) if args.zones else None}
        path = Path(str(result_path(prompt, Path("outputs/rank")).with_suffix("")) + ".state.json")
        save_state(path, state)
        print(f"[{prompt}] 상태 {path}", flush=True)
        run_rank_search(path, tracks, args.md_top)


def start_agent(args, tracks) -> None:
    from cctv.agent import new_state
    from cctv.batch import save_state

    for prompt in args.prompt:
        state = new_state(prompt, args.model, args.threshold)
        state |= {"tracks_files": [str(f) for f in args.tracks], "limit": args.limit,
                  "zones_dir": str(args.zones) if args.zones else None}
        path = Path(str(result_path(prompt, Path("outputs/agent")).with_suffix("")) + ".state.json")
        save_state(path, state)
        print(f"[{prompt}] 상태 {path}", flush=True)
        run_agent_search(path, tracks, args.md_top)


def resume_batch(state_path: Path, md_top: int) -> None:
    state = json.loads(state_path.read_text())
    files = state["tracks_files"]
    if state.get("rank"):
        return run_rank_search(state_path, [t for f in files for t in load_tracks(Path(f))], md_top)
    if state.get("agent"):
        return run_agent_search(state_path, [t for f in files for t in load_tracks(Path(f))], md_top)
    run_batch(state_path, [t for f in files for t in load_tracks(Path(f))], md_top)


def start_batch(llm, args, tracks, zone_files, camera_of) -> None:
    """프롬프트를 모두 해석하고 물을 것을 먼저 다 물은 뒤 보낸다."""
    from cctv.ask import ask
    from cctv.batch import make_plan, save_state

    paths = []
    for prompt in args.prompt:
        state = make_plan(llm, prompt, tracks, zone_files, camera_of, args.zones, ask, args.threshold, args.action_length)
        state |= {"tracks_files": [str(f) for f in args.tracks], "limit": args.limit}
        path = Path(str(result_path(prompt).with_suffix("")) + ".batch.json")
        save_state(path, state)
        paths.append(path)
        print(f"[{prompt}] 질의 {state['query']}")
        for cam, z in state["zones_chosen"].items():
            print(f"  구역 {cam}({z['by']}): {'전부' if z['all'] else ', '.join(z['zones'])}"
                  + (f" (그다음 길: {', '.join(z['path'])})" if z.get('path') else "") + f" | {z['reason']}")
        print(f"  종류 순서: {' → '.join(state['kinds']['order'])} | {state['kinds']['reason']}")
        if args.action_length:
            g = state["gap_s"]
            print(f"  행동 길이 {state['query'].get('action_s')}초 → " + (f"칸 간격 {g}초" if g else "미리 만든 격자 사용"))
        print(f"  후보 {len(state['items'])}장, 해석 사용량 {state['usage']['plan']}\n  상태 {path}", flush=True)
    for path in paths:
        run_batch(path, tracks, args.md_top)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="*")
    ap.add_argument("--tracks", type=Path, nargs="+")
    ap.add_argument("--batch", action="store_true", help="OpenAI Batch API로 300장씩 판단한다(--model 필요)")
    ap.add_argument("--limit", type=int, default=0, help="--batch·--agent·--rank: 모두 합쳐 이 장수까지만(0이면 제한 없음)")
    ap.add_argument("--resume", type=Path, help="--batch·--agent·--rank: 상태 파일(.batch.json, .state.json)에서 이어 하기")
    ap.add_argument("--agent", action="store_true", help="에이전트가 툴로 후보를 골라 일반 API로 판단한다(--model 필요)")
    ap.add_argument("--rank", action="store_true",
                    help="terra가 조건·가중치·구역을 한 번 답하고, 점수 높은 후보부터 일반 API로 판단한다(--model 필요)")
    ap.add_argument("--action-length", action="store_true",
                    help="--batch: 모델이 답한 행동 길이에 맞춰 격자 사진을 새로 만든다")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget", type=int, default=300, help="점수를 매길 트랙 수, 0이면 모두")
    ap.add_argument("--threshold", type=float, default=0.5, help="이 점수 이상이면 match(이유는 모델이 yes로 답할 때 함께 받는다)")
    ap.add_argument("--md-top", type=int, default=30, help=".md에 넣을 점수 상위 트랙 수")
    ap.add_argument("--widen", choices=("if-none", "never", "always"), default="if-none",
                    help="if-none: targets 클래스 먼저, match가 없을 때만 나머지 / never: targets만 / always: 모두")
    ap.add_argument("--model", help="OpenAI 모델 이름(예: gpt-6.1-terra). 주면 대상·조건 판단(0~100 점수)")
    ap.add_argument("--zones", type=Path, help="구역 파일 폴더(예: cache/zones_terra). 주면 모델이 고른 구역부터 본다")
    args = ap.parse_args()
    if args.resume:
        return resume_batch(args.resume, args.md_top)
    if not args.prompt or not args.tracks:
        ap.error("prompt와 --tracks가 필요하다(--resume이 아니면)")
    if args.agent and (not args.model or args.batch or args.action_length):
        ap.error("--agent에는 --model이 필요하고, --batch·--action-length와 함께 쓰지 않는다")
    if args.rank and (not args.model or args.agent or args.batch or args.action_length):
        ap.error("--rank에는 --model이 필요하고, --agent·--batch·--action-length와 함께 쓰지 않는다")
    if args.action_length and not args.batch:
        ap.error("--action-length는 --batch와 함께 쓴다")
    if args.batch and not args.model:
        ap.error("--batch에는 --model이 필요하다")

    tracks = [t for f in args.tracks for t in load_tracks(f)]
    if args.rank:
        return start_rank(args, tracks)
    if args.agent:
        return start_agent(args, tracks)
    llm = LLM(OPENAI, args.model) if args.model else LLM()
    zone_files, camera_of = {}, {}
    if args.zones:
        from cctv.search import video_of
        from cctv.zones import load_zone_maps

        camera_of, zone_files = load_zone_maps(args.zones, {video_of(t.id) for t in tracks})
        print(f"구역: 카메라 {len(zone_files)}대({', '.join(sorted(zone_files))}), 영상 {len(camera_of)}개", flush=True)
    if args.batch:
        return start_batch(llm, args, tracks, zone_files, camera_of)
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
            zone_files=zone_files,
            camera_of=camera_of,
        )
        save_result(res, path)
        md = save_markdown(res, path, args.md_top)
        rs = res["results"]
        pos = sum(bool(r["match"]) for r in rs)
        err = sum(bool(r.get("error")) for r in rs)
        low = sum(r.get("yn_mass", 1.0) < 0.5 for r in rs if r["p_match"] is not None)
        print(f"  질의 {res['query']}")
        for cam, z in res["zones_chosen"].items():
            print(f"  구역 {cam}: {'전부' if z['all'] else ', '.join(z['zones'])} | {z['reason']}")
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
