"""끝난 새 검색(web-N)의 판단을 다른 판단 모델로 다시 해 맞대 본다.

같은 검색을 처음부터 두 번 돌리면 판단 답에 따라 계획이 갈라져 비교가 되지 않는다. 그래서 그 검색이 판단한
(장면, 질문)을 같은 사진(같은 mode·step_ms로 다시 계획하면 같은 파일)으로 다른 모델에 보낸다.

실행(프로젝트 폴더에서):
    uv run --env-file .env python -m scripts.compare_judge outputs/finder/web-12 --against terra --limit-krw 300
    uv run python -m scripts.compare_judge outputs/finder/web-4 --against qwen       # 돈이 들지 않는다

- 장면은 체크포인트(graph.sqlite)에서, 판단 호출(질문·mode·step_ms·답)은 trace.jsonl에서 읽는다.
- terra는 장면당 약 3원(2026-12-24 프레임 시험 실측 2.94원)이다. --limit-krw를 넘으면 남은 장면은 보내지 않는다.
  비용은 장부(data/cost.sqlite)에 compare-<폴더>-<모델>로 적는다.
- 답은 <폴더>/compare_<모델>.sqlite에 저장해 다시 돌려도 두 번 보내지 않는다. 장면별 결과는 compare_<모델>.jsonl.
"""

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

from cctv.finder.cost import Ledger
from cctv.finder.judge import Answers, Judge
from cctv.finder.photos import Scene
from cctv.finder.run import COST_DB, JUDGES, make_judge_fn
from cctv.finder.tools import Workspace


def load_state(d: Path) -> dict:
    from langgraph.checkpoint.sqlite import SqliteSaver

    conn = sqlite3.connect(d / "graph.sqlite", check_same_thread=False)
    try:
        t = SqliteSaver(conn).get_tuple({"configurable": {"thread_id": d.name}})
        if t is None:
            raise SystemExit(f"체크포인트가 없다: {d / 'graph.sqlite'}")
        return t.checkpoint["channel_values"]
    finally:
        conn.close()


def judged(d: Path) -> list[dict]:
    """trace.jsonl의 judge 호출 → [{scene_id, question, mode, step_ms, answer}]. 같은 (장면, 질문)은 마지막 것."""
    rows: dict[tuple, dict] = {}
    for line in (d / "trace.jsonl").read_text().splitlines():
        t = json.loads(line)
        if t.get("kind") != "tool" or t.get("name") != "judge" or not isinstance(t.get("result"), dict):
            continue
        a, r = t["args"], t["result"]
        if "question" not in r:
            continue
        got = [(x["id"], x["answer"]) for x in r.get("yes_or_unsure", [])] + [(i, "no") for i in r.get("no_ids", [])]
        for sid, ans in got:
            rows[(sid, r["question"])] = {"scene_id": sid, "question": r["question"], "mode": a.get("mode", "crop"),
                                          "step_ms": float(a.get("step_ms") or 500), "answer": ans}
    return list(rows.values())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--against", choices=JUDGES, help="비교할 모델(없으면 그 검색에서 쓰지 않은 쪽)")
    ap.add_argument("--limit-krw", type=int, default=300)
    ap.add_argument("--max", type=int, default=0, help="볼 장면 수 상한(0이면 모두)")
    a = ap.parse_args(argv)
    d: Path = a.dir
    job = json.loads((d / "job.json").read_text())
    base = job.get("judge") or "terra"
    against = a.against or next(j for j in JUDGES if j != base)
    if against == base:
        raise SystemExit(f"그 검색도 {base}로 판단했다. 다른 모델을 고른다")
    scenes = load_state(d).get("scenes", {})
    rows = [r for r in judged(d) if r["scene_id"] in scenes]
    if a.max:
        rows = rows[: a.max]
    print(f"{d.name}: {base}로 판단한 {len(rows)}건을 {against}로 다시 본다", flush=True)
    if against == "terra":
        print(f"  예상 비용 약 {len(rows) * 3}원(장면당 약 3원), 한도 {a.limit_krw}원", flush=True)

    ws = Workspace(job["videos"], zones_dir=Path(job.get("zones_dir") or "cache/zones_terra"), out_dir=d / "photos")
    sid = f"compare-{d.name}-{against}"
    ledger = Ledger(COST_DB)
    ledger.open_search(sid, a.limit_krw)
    answers = Answers(d / f"compare_{against}.sqlite")
    out = d / f"compare_{against}.jsonl"
    try:
        judge = Judge(sid, make_judge_fn(against, d), ledger, answers)
        by_q: dict[str, list[dict]] = {}
        for r in rows:
            by_q.setdefault(r["question"], []).append(r)
        results = []
        for q, rs in by_q.items():
            items = [(sc, ws.scene_photos(sc, r["mode"], r["step_ms"]))
                     for r in rs for sc in [Scene.from_dict(scenes[r["scene_id"]])]]
            jr = judge.run(items, q)
            got = {v.scene_id: v for v in jr.verdicts}
            for r in rs:
                v = got.get(r["scene_id"])
                results.append(r | {"base": base, "against": against, "other": v.answer if v else "skipped",
                                    "other_reason": v.reason if v else ""})
            if jr.budget_hit:
                print("  비용 한도에 걸려 멈췄다", flush=True)
                break
        out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in results))
        table = Counter((x["answer"], x["other"]) for x in results)
        print(f"\n{base}(행) × {against}(열)")
        cols = ["yes", "unsure", "no", "error", "skipped"]
        print("        " + "".join(f"{c:>9}" for c in cols))
        for b in ("yes", "unsure", "no"):
            print(f"{b:>8}" + "".join(f"{table[(b, c)]:>9}" for c in cols))
        s = ledger.summary(sid)
        print(f"\n쓴 돈 {s['spent_krw']:.0f}원, 호출 {s['calls']}번, GPU {s['gpu_s']:.0f}초. 장면별 결과: {out}")
    finally:
        answers.close()
        ledger.close()


if __name__ == "__main__":
    main()
