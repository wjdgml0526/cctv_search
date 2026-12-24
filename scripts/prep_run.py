"""병렬 2단계 전처리를 영상마다 돌려 캐시에 저장한다.

실행(프로젝트 폴더에서):
    uv run python -m scripts.prep_run motion /hdd/data/cctv_data/*/CH02.avi
    uv run python -m scripts.prep_run sweep  /hdd/data/meva/videos/*.r13.avi   # GPU: vLLM을 내린다

단계(대형폐기물 무단투기 추적 "병렬 2단계 설계"):
- motion: 배경 차분 구간과 덩어리 박스(빛 변화 포함) → cache/motion/<영상>.json
- sweep: 영상 전체 YOLO 검출(추적 없음), 정지 표시 → cache/sweep/<영상>.json
- candidates: 둘을 합쳐 후보 묶음 ①②③ → cache/candidates/<영상>/candidates.json
- track: 후보 시간창에서만 추적하고 시간창 격자를 만든다 → cache/candidates/<영상>/tracks.json
- clip: 2fps 표본마다 화면 전체·트랙 사진·차분 사진을 SigLIP 2로 임베딩한다(GPU) → cache/clip/<영상>/
- zones: 카메라마다 화면을 구역으로 나눈다(vLLM 필요, YOLO 안 씀) → cache/zones/<카메라>.json
  영상들을 카메라별로 묶어 처리한다. --grid 12x8, --out 다른폴더 로 칸 수를 바꿔 비교할 수 있다.
  --model gpt-6.1-terra 처럼 주면 OpenAI API를 쓴다(uv run --env-file .env ...).
이미 캐시가 있으면 건너뛴다(--force로 다시 만든다).
GPU 단계(sweep, track, clip)는 영상마다 GPU 잠금(cctv/finder/gpu.py)을 잡고 돈다. 새 검색의 판단 서버
(Qwen3.6, VRAM 약 18GB)와 같이 돌면 메모리가 모자라서다.
"""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

from cctv.finder.gpu import gpu_lock
from cctv.video import camera_key, video_key

STAGES = ("motion", "sweep", "candidates", "track", "clip", "zones")
GPU_STAGES = ("sweep", "track", "clip")


def run_motion(video: Path, force: bool) -> str:
    from cctv.motion import MotionParams, detect_motion, save_motion

    out = Path("cache/motion") / f"{video_key(video)}.json"
    # 직렬 때 만든 캐시(구간만 있음)는 다시 만든다
    if out.exists() and not force and "light_boxes" in json.loads(out.read_text()):
        return "있음"
    params = MotionParams()
    result = detect_motion(video, params)
    save_motion(out, result, params, str(video))
    total = sum(e - s for s, e in result.segments) / 1000
    return (
        f"구간 {len(result.segments)}개 {total:.0f}초, 움직임 시점 {len(result.boxes)}개, "
        f"빛 변화 시점 {len(result.light_boxes)}개"
    )


def run_sweep(video: Path, force: bool) -> str:
    from cctv.sweep import SweepParams, save_sweep, sweep_video

    out = Path("cache/sweep") / f"{video_key(video)}.json"
    if out.exists() and not force:
        return "있음"
    params = SweepParams()
    samples = sweep_video(video, params)
    save_sweep(out, samples, params, str(video))
    n = sum(len(d) for _, d in samples)
    st = sum(x[6] for _, d in samples for x in d)
    return f"표본 {len(samples)}개, 검출 {n}개(정지 {st}개)"


def run_candidates(video: Path, force: bool) -> str:
    from cctv.candidates import CandParams, build_candidates, save_candidates
    from cctv.motion import load_motion
    from cctv.sweep import load_sweep

    key = video_key(video)
    out = Path("cache/candidates") / key / "candidates.json"
    if out.exists() and not force:
        return "있음"
    params = CandParams()
    cands = build_candidates(
        key, load_motion(Path("cache/motion") / f"{key}.json"), load_sweep(Path("cache/sweep") / f"{key}.json"), params
    )
    save_candidates(out, cands, params)
    by: dict[str, int] = {}
    for c in cands:
        k = f"{'①②③'[c.group - 1]}{'정지' if c.static else ''}{'빛' if c.light else ''}"
        by[k] = by.get(k, 0) + 1
    return f"후보 {len(cands)}개 " + ", ".join(f"{k} {v}" for k, v in sorted(by.items()))


def run_track(video: Path, force: bool) -> str:
    from cctv.candidates import load_candidates
    from cctv.refine import RefineParams, refine_video
    from cctv.track import save_tracks
    from cctv.video import clock, start_time_or_none

    key = video_key(video)
    base = Path("cache/candidates") / key
    out = base / "tracks.json"
    if out.exists() and not force:
        return "있음"
    start = start_time_or_none(video)
    params = RefineParams()
    tracks = refine_video(
        video,
        load_candidates(base / "candidates.json"),
        base / "grids",
        params,
        label_time=lambda ms: clock(start, ms),
    )
    save_tracks(out, tracks, params)
    with_grid = [t for t in tracks if t.grids]
    by: dict[int, int] = {}
    for t in with_grid:
        by[t.group] = by.get(t.group, 0) + 1
    return (
        f"트랙 {len(tracks)}개, 격자 있는 트랙 {len(with_grid)}개 "
        f"(묶음별 {dict(sorted(by.items()))}), 격자 {sum(len(t.grids) for t in tracks)}장"
    )


_encoder = None  # 여러 영상을 돌 때 모델을 한 번만 올린다


def run_clip(video: Path, force: bool) -> str:
    from cctv.clip_index import (
        KINDS,
        ClipParams,
        CropPlan,
        SiglipEncoder,
        build_index,
        index_ok,
        sample_frames,
        save_index,
    )
    from cctv.motion import load_motion
    from cctv.track import load_tracks

    global _encoder
    key = video_key(video)
    out = Path("cache/clip") / key
    params = ClipParams()
    if index_ok(out, params) and not force:
        return "있음"
    plan = CropPlan.build(
        key,
        load_tracks(Path("cache/candidates") / key / "tracks.json"),
        load_motion(Path("cache/motion") / f"{key}.json"),
        params,
    )
    _encoder = _encoder or SiglipEncoder(params.model)
    rows, emb = build_index(sample_frames(video, params.sample_ms), plan, _encoder.images, params)
    save_index(out, rows, emb, params, str(video))
    by = {k: sum(r[1] == k for r in rows) for k in KINDS}
    return "사진 " + ", ".join(f"{k} {v}" for k, v in by.items())


def run_zones(camera: str, videos: list[Path], force: bool, out_dir: Path, grid: str, llm) -> str:
    from cctv.zones import ZoneParams, build_zones

    if (out_dir / f"{camera}.json").exists() and not force:
        return "있음"
    cols, rows = map(int, grid.lower().split("x"))
    r = build_zones(llm, camera, videos, out_dir, ZoneParams(cols=cols, rows=rows))
    names = ", ".join(f"{z['name']}({len(z['cells'])})" for z in r["zones"])
    u = r.get("usage") or {}
    tok = f", 입력 {u.get('prompt_tokens', 0):,}·출력 {u.get('completion_tokens', 0):,}토큰" if u else ""
    return f"클립 {len(videos)}개, 프레임 {len(r['frames'])}장{', 흑백' if r['gray'] else ''}, 구역 {len(r['zones'])}개: {names}{tok}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("videos", type=Path, nargs="+")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--grid", default="8x6", help="zones: 열x행")
    ap.add_argument("--out", type=Path, default=Path("cache/zones"), help="zones: 저장 폴더")
    ap.add_argument("--model", help="zones: OpenAI 모델 이름(예: gpt-6.1-terra). 없으면 vLLM 서버")
    args = ap.parse_args()

    videos = [v for v in args.videos if not v.name.startswith("._")]  # 맥 메타데이터 파일
    if args.stage == "zones":
        from cctv.llm import LLM, OPENAI

        llm = LLM(OPENAI, args.model) if args.model else LLM()
        by: dict[str, list[Path]] = {}
        for v in videos:
            by.setdefault(camera_key(v), []).append(v)
        for cam, vs in by.items():
            t0 = time.perf_counter()
            msg = run_zones(cam, sorted(vs), args.force, args.out, args.grid, llm)
            print(f"[zones] {cam}: {msg} ({time.perf_counter() - t0:.0f}초)", flush=True)
        return

    run = {
        "motion": run_motion,
        "sweep": run_sweep,
        "candidates": run_candidates,
        "track": run_track,
        "clip": run_clip,
    }[args.stage]
    for v in videos:
        t0 = time.perf_counter()
        with gpu_lock() if args.stage in GPU_STAGES else nullcontext():
            msg = run(v, args.force)
        print(f"[{args.stage}] {video_key(v)}: {msg} ({time.perf_counter() - t0:.0f}초)", flush=True)


if __name__ == "__main__":
    main()
