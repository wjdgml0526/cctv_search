"""웹 검색 하나를 새 검색(finder)으로 돌리는 프로세스. 작업자(app/worker/finder_job.py)가 띄운다.

    python -m cctv.finder.run --dir outputs/finder/web-<번호> [--reply '{"more": true}']

폴더에 둘 것(작업자가 쓴다):
- job.json: {"search_id", "prompt", "videos", "limit_krw", "mode", "zones_dir", "judge"}
  judge: 판단 모델. qwen(로컬 Qwen3.6, judge_server.py가 묶음마다 띄운다) / terra. 없으면 terra(예전 검색 폴더).
- inbox.json(없어도 됨): 검색 중에 사람이 보낸 것 {"mode": one/all, "confirmed": [장면 번호]}
프로세스가 쓰는 것:
- view.json: 마디가 끝날 때마다 웹에 보여 줄 상태(질문, 판단한 장면, 보여 준 장면, 결과, 본 범위). 금액은 없다.
- graph.sqlite(체크포인트), answers.sqlite(판단 답), trace.jsonl, photos/, code/, judge_server.log(qwen일 때)
사람에게 물을 것이 생기면 view.json의 question에 적고 끝난다(종료 코드 0). 답은 --reply로 주고 다시 띄운다.
비용 장부는 CCTV_COST_DB(기본 data/cost.sqlite)에 검색 번호 web-<번호>로 적는다.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from cctv.finder.cost import Ledger
from cctv.finder.coverage import coverage
from cctv.finder.judge import Answers, Judge, LlamaJudge, OpenAIJudge
from cctv.finder.loop import Loop, make_planner, run
from cctv.finder.sandbox import Sandbox
from cctv.finder.tools import Workspace

COST_DB = Path(os.environ.get("CCTV_COST_DB", "data/cost.sqlite"))


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, default=str))
    os.replace(tmp, path)


def view_of(values: dict, ws: Workspace | None = None, question: dict | None = None) -> dict:
    """웹에 보여 줄 것만 추린다."""
    scenes = values.get("scenes", {})
    verdicts = []
    for sid, v in values.get("verdicts", {}).items():
        sc = scenes.get(sid)
        if sc is None:
            continue
        verdicts.append({"scene_id": sid, "video": sc["video"], "start_ms": sc["start_ms"], "end_ms": sc["end_ms"],
                         "answer": v.get("answer"), "reason": v.get("reason", ""), "question": v.get("question", ""),
                         "photos": v.get("photos", [])})
    cov = None
    if values.get("scope") and ws is not None:
        try:
            cov = coverage(values, ws)
        except (OSError, ValueError, KeyError):
            cov = None
    return {"status": values.get("status") or ("waiting" if question else "running"), "mode": values.get("mode", ""),
            "steps": values.get("steps", 0), "question": question, "verdicts": verdicts,
            "shown": values.get("shown", {}), "confirmed": list(values.get("confirmed", {})),
            "result": values.get("result"), "coverage": cov}


JUDGES = ("qwen", "terra")


def make_judge_fn(kind: str, d: Path):
    """job.json의 judge → 판단 모델 함수."""
    if kind == "qwen":
        from cctv.finder.judge_server import server_from_env

        return LlamaJudge(server_from_env(log=d / "judge_server.log"))
    if kind == "terra":
        return OpenAIJudge()
    raise ValueError(f"없는 판단 모델: {kind} (있는 것: {', '.join(JUDGES)})")


def main(argv: list[str] | None = None, chat=None, judge_fn=None, sandbox=None, ws: Workspace | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--reply", default=None)
    a = ap.parse_args(argv)
    d: Path = a.dir
    job = json.loads((d / "job.json").read_text())
    sid = d.name
    ledger = Ledger(COST_DB)
    answers = Answers(d / "answers.sqlite")
    try:
        ws = ws or Workspace(job["videos"], zones_dir=Path(job.get("zones_dir") or "cache/zones_terra"),
                             out_dir=d / "photos")
        judge = Judge(sid, judge_fn or make_judge_fn(job.get("judge") or "terra", d), ledger, answers)

        def inbox() -> dict | None:
            try:
                return json.loads((d / "inbox.json").read_text())
            except (OSError, ValueError):
                return None

        loop = Loop(sid, chat or make_planner(), ledger, ws, out_dir=d.parent, judge=judge,
                    sandbox=sandbox or Sandbox(d / "code"), inbox=inbox)

        def on_state(values: dict) -> None:
            _write(d / "view.json", view_of(values, ws))

        values = run(loop, job["prompt"], int(job.get("limit_krw") or 1000), reply=json.loads(a.reply) if a.reply else None,
                     mode=job.get("mode") or "", on_state=on_state)
        q = values.pop("question", None)
        _write(d / "view.json", view_of(values, ws, q))
        print(f"검색 {sid}: {'질문을 기다림' if q else values.get('status')}", flush=True)
        return 0
    finally:
        answers.close()
        ledger.close()


if __name__ == "__main__":
    sys.exit(main())
