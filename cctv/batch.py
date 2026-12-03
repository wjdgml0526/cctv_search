"""후보를 묶음씩 OpenAI Batch API(정가의 반값, 최대 24시간)로 판단한다.

1. make_plan: 프롬프트 해석 → 구역 고르기(헷갈리면 사람에게) → 종류 순서 → 볼 순서. 상태 파일에 저장
2. run: 앞에서부터 한 묶음(한 단계 안에서 최대 chunk장)씩 보내고 기다린다
   - 기준값 이상이 있으면 사람이 "찾았다/없다"를 고른다
   - 없으면 다음 묶음까지 누적 auto_limit장 이하일 때만 자동으로 넘어가고, 넘으면 묻는다
상태 파일에 Batch 번호를 남겨, 중간에 꺼져도 같은 요청을 다시 보내지 않고 이어서 받는다.
"""

import io
import json
import os
import time
from pathlib import Path

from openai import APIConnectionError, InternalServerError, RateLimitError

from cctv.action import ActionGrids, Spacing, spacing_of
from cctv.search import (
    attr_messages,
    attr_schema,
    attr_score,
    choose_kinds,
    grids_of,
    kind_of,
    parse_prompt,
    plan_items,
    save_markdown,
    save_result,
)
from cctv.track import Track
from cctv.zones import choose_zones, confirm_zones

DONE = ("completed", "expired", "failed", "cancelled")
# 2026-12-02 실측(판단 150회, 입력 $1·출력 $5 / 100만 토큰)의 절반. 물을 때 보여 주는 어림값
USD_PER_GRID = 0.0009


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    tmp.rename(path)


def make_plan(llm, prompt, tracks, zone_files, camera_of, zones_dir, ask, threshold=0.5, action=False) -> dict:
    """action: 프롬프트의 행동 길이로 격자 간격을 정한다. 길이를 못 받으면 미리 만든 격자를 쓴다."""
    usage0 = dict(llm.usage)
    query = parse_prompt(llm, prompt, attrs=True, action=action)
    sp = spacing_of(query.get("action_s")) if action else None
    grids = ActionGrids(tracks, sp).paths if sp else grids_of
    zones = {}
    for cam, zf in zone_files.items():
        zones[cam] = confirm_zones(choose_zones(llm, prompt, zf), cam, prompt, zf, zones_dir, ask)
    counts: dict[str, int] = {}
    for t in tracks:
        counts[kind_of(t)] = counts.get(kind_of(t), 0) + len(grids(t))
    kinds = choose_kinds(llm, prompt, counts)
    return {
        "prompt": prompt,
        "model": llm.model,
        "threshold": threshold,
        "query": query,
        "zones_chosen": zones,
        "kinds": kinds,
        "kind_counts": counts,
        "items": plan_items(tracks, query, kinds["order"], zones, zone_files, camera_of, grids),
        "gap_s": sp.gap_s if sp else None,
        "zone_ask": True,  # 오가는 길·구역 밖으로 넘어가기 전에 묻는다
        "chunks": [],
        "answers": {},
        "denied": [],  # 사람이 "없다"고 한 번호
        "status": "running",
        "usage": {"plan": llm.usage_since(usage0), "batch": {"prompt_tokens": 0, "completion_tokens": 0}},
    }


def next_chunk(state: dict, chunk: int, limit: int) -> list[int]:
    """다음 묶음의 번호들. 한 단계 안에서 chunk장까지, 모두 합쳐 limit장까지(0이면 제한 없음)."""
    pos = sum(len(c["idx"]) for c in state["chunks"] if not c.get("resend"))
    room = min(chunk, limit - pos) if limit else chunk
    items = state["items"]
    if pos >= len(items) or room <= 0:
        return []
    stage = items[pos][2]
    out = []
    for i in range(pos, min(pos + room, len(items))):
        if items[i][2] != stage:
            break
        out.append(i)
    return out


def prepare_of(state: dict, tracks: list[Track]):
    """상태에 격자 간격이 있으면 보낼 격자를 만드는 함수. 예전 상태 파일은 None(격자가 이미 있다)."""
    return ActionGrids(tracks, Spacing(state["gap_s"])).prepare if state.get("gap_s") else None


def zone_shift(state: dict, idx: list[int]) -> str | None:
    """다음 묶음이 고른 구역을 벗어나 처음으로 더 넓은 곳을 보면 그곳 이름."""
    sent = [i for c in state["chunks"] if not c.get("resend") for i in c["idx"]]
    if not state.get("zone_ask") or not sent or not idx:
        return None
    old, new = (state["items"][i][2] // 2 for i in (sent[-1], idx[0]))
    return {2: "오가는 길", 3: "구역 밖"}.get(new) if new > old else None


def request_body(state: dict, i: int) -> dict:
    q = state["query"]
    return {
        "model": state["model"],
        "max_completion_tokens": 1000,
        "messages": attr_messages(state["prompt"], q, state["items"][i][1]),
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "out", "schema": attr_schema(q["attributes"]), "strict": True},
        },
    }


def request_line(state: dict, i: int) -> str:
    body = request_body(state, i)
    return json.dumps({"custom_id": str(i), "method": "POST", "url": "/v1/chat/completions", "body": body})


class BatchRun:
    usd_per_grid = USD_PER_GRID
    usage_key = "batch"
    dense = False  # 애매한 장면을 촘촘히 다시 보는지. Batch는 너무 오래 걸려 하지 않는다

    def __init__(self, client, state: dict, path: Path, ask, log=print, poll_s=60.0, chunk=300, auto_limit=300, limit=0, prepare=None):
        self.client, self.state, self.path, self.ask, self.log = client, state, path, ask, log
        self.poll_s, self.chunk, self.auto_limit, self.limit = poll_s, chunk, auto_limit, limit
        self.prepare = prepare  # 보낼 격자 경로들을 받아 없는 것을 만든다

    def save(self):
        save_state(self.path, self.state)

    def submit(self, idx: list[int], resend: bool = False, key: str | None = None) -> None:
        """보내기 전에 표시를 남긴다. 보내는 중에 꺼지면 이 표시로 이미 보낸 Batch를 찾는다.
        key: 에이전트가 같은 묶음을 두 번 보내지 않으려고 붙이는 이름표."""
        c = {"idx": idx, "token": f"{self.path.stem}-{len(self.state['chunks'])}"[-64:], "batch_id": None, "status": "submitting"}
        if resend:
            c["resend"] = True
        if key:
            c["key"] = key
        self.state["chunks"].append(c)
        self.save()
        self._create(c)

    def _create(self, c: dict) -> None:
        if self.prepare:
            self.prepare([self.state["items"][i][1] for i in c["idx"]])
        data = "\n".join(request_line(self.state, i) for i in c["idx"]).encode()
        f = self.client.files.create(file=("batch.jsonl", io.BytesIO(data)), purpose="batch")
        b = self.client.batches.create(
            input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h",
            metadata={"token": c["token"]},
        )
        c["batch_id"], c["status"] = b.id, "sent"
        self.save()
        self.log(f"보냄: {len(c['idx'])}장 ({b.id})")

    def recover(self, c: dict) -> None:
        for b in self.client.batches.list(limit=100).data:
            if (b.metadata or {}).get("token") == c["token"]:
                c["batch_id"], c["status"] = b.id, "sent"
                self.save()
                return
        self._create(c)

    def wait(self, c: dict) -> None:
        while True:
            try:
                b = self.client.batches.retrieve(c["batch_id"])
                if b.status in DONE:
                    break
            except (APIConnectionError, InternalServerError, RateLimitError) as e:
                self.log(f"상태 확인 실패, 다시 시도: {type(e).__name__}")
            time.sleep(self.poll_s)
        if b.status == "failed":
            raise RuntimeError(f"Batch가 거부됐다: {b.errors}")
        for fid in (b.output_file_id, b.error_file_id):
            if fid:
                for line in self.client.files.content(fid).text.splitlines():
                    if line.strip():
                        self.read(json.loads(line))
        c["status"] = b.status
        self.save()

    def read(self, r: dict) -> None:
        i, resp = r["custom_id"], r.get("response") or {}
        self.store(i, resp.get("body") or {}, r.get("error"))

    def store(self, i: str, body: dict, error=None) -> None:
        """답 하나를 상태에 넣는다. 파일에 저장하지는 않는다."""
        u = body.get("usage") or {}
        for k in ("prompt_tokens", "completion_tokens"):
            self.state["usage"][self.usage_key][k] += u.get(k) or 0
        try:
            a = json.loads(body["choices"][0]["message"]["content"])
            self.state["answers"][i] = {**a, "p": attr_score(a)}
        except (KeyError, IndexError, TypeError, ValueError):
            self.state["answers"][i] = {"error": str(error or body.get("error") or "답을 읽지 못함")[:300]}

    def matches(self, low: float | None = None) -> list[int]:
        """기준값(low를 주면 low) 이상이고 사람이 아직 "없다"고 하지 않은 번호들."""
        low = self.state["threshold"] if low is None else low
        return [
            int(i) for i, a in self.state["answers"].items()
            if a.get("p", 0) >= low and int(i) not in self.state["denied"]
        ]

    def failed(self, c: dict) -> list[int]:
        return [i for i in c["idx"] if "p" not in self.state["answers"].get(str(i), {})]

    def run(self, write) -> dict:
        """write(state) → 결과 파일 경로. 사람에게 묻기 전마다 새로 쓴다."""
        st = self.state
        while st["status"] == "running":
            c = st["chunks"][-1] if st["chunks"] else None
            if c and c["status"] == "submitting":
                self.recover(c)
            if c and c["status"] == "sent":
                self.wait(c)
            if c and self.failed(c) and not c.get("handled"):
                bad = self.failed(c)
                c["handled"] = True
                self.save()
                if self.ask(f"판단 {len(bad)}장이 실패했습니다. 다시 보낼까요? (약 {len(bad) * self.usd_per_grid:.2f}달러)",
                            ["다시 보내기", "건너뛰기"])[0] == 0:
                    self.submit(bad, resend=True)
                    continue
            idx = next_chunk(st, self.chunk, self.limit)
            judged = sum(len(x["idx"]) for x in st["chunks"] if not x.get("resend"))
            rest = len(st["items"]) - judged
            after = f"다음 묶음 {len(idx)}장, 약 {len(idx) * self.usd_per_grid:.2f}달러. 남은 후보 {rest}장"
            shift = zone_shift(st, idx)
            if shift:
                after += f". 여기부터는 {shift}입니다"
            hits = self.matches()
            if hits:
                md = write(st)
                if self.ask(f"후보 {len(hits)}장이 기준값 이상입니다. 결과를 보고 골라 주세요: {md}\n{after}",
                            ["찾았다", "없다(다음으로)"])[0] == 0:
                    st["status"] = "found"
                    break
                st["denied"] += hits
                self.save()
            elif idx and c and (shift or judged + len(idx) > self.auto_limit):
                write(st)
                if self.ask(f"아직 못 찾았습니다. 더 볼까요? {after}", ["더 보기", "그만"])[0] == 1:
                    st["status"] = "stopped"
                    break
            if not idx:
                st["status"] = "limit" if rest else "not_found"
                break
            self.submit(idx)
        self.save()
        write(st)
        return st


def to_result(state: dict, tracks: list[Track]) -> dict:
    """상태 → search()와 같은 결과 형식. 트랙 점수는 판단한 창의 최댓값."""
    by = {t.id: t for t in tracks}
    best: dict[str, dict] = {}
    for i, a in state["answers"].items():
        tid, grid, stage = state["items"][int(i)]
        t = by[tid]
        p = a.get("p")
        old = best.get(tid)
        if old and (p is None or (old["p_match"] is not None and old["p_match"] >= p)):
            continue
        best[tid] = {
            "track_id": tid, "cls": t.cls or "차분", "group": t.group, "static": t.static, "light": t.light,
            "kind": kind_of(t), "stage": stage, "start_ms": t.start_ms, "end_ms": t.end_ms, "grid": grid,
            "p_match": p, "match": None if p is None else p >= state["threshold"],
            "reason": a.get("reason", ""), "subject": a.get("subject"), "attributes": a.get("attributes", []),
            **({"error": a["error"]} if p is None else {}),
        }
    rs = sorted(best.values(), key=lambda r: (r["p_match"] is None, -(r["p_match"] or 0.0)))
    return {
        **{k: state[k] for k in ("prompt", "query", "model", "threshold", "zones_chosen", "kinds", "status", "usage")},
        "judge_mode": state.get("judge", "batch"), "candidates": len({x[0] for x in state["items"]}),
        "judged_grids": len(state["answers"]), "results": rs,
    }


def scene_score(state: dict, scene: dict) -> tuple[float, int]:
    """장면의 점수와 그 사진 번호. 다시 본 사진의 답이 있으면 그 최고점, 없으면 처음 사진의 최고점."""
    ok = [i for i in scene["dense"] if "p" in state["answers"].get(str(i), {})]
    return max((state["answers"][str(i)]["p"], i) for i in ok or scene["photos"])


def save_scenes(state: dict, scenes: list[dict], path: Path) -> Path:
    """애매한 장면들을 점수 내림차순으로 보여 주는 .md. 다시 본 사진과 처음 사진을 함께 넣는다."""
    lines = [f"# {state['prompt']}: 애매한 장면 {len(scenes)}개", ""]
    for n, sc in enumerate(sorted(scenes, key=lambda x: -scene_score(state, x)[0]), 1):
        best = scene_score(state, sc)[1]
        first = max(sc["photos"], key=lambda i: state["answers"][str(i)]["p"])
        lines += [f"## {n}. `{state['items'][best][0]}`", ""]
        shown = [("다시 본 사진", best)] if best != first else []
        for name, i in [*shown, ("처음 사진", first)]:
            a = state["answers"][str(i)]
            lines += [f"{name} p={a['p']:.2f}", "", f"> {a.get('reason', '')}", "",
                      f"![]({os.path.relpath(state['items'][i][1], path.parent)})", ""]
    path.write_text("\n".join(lines))
    return path


def writer(tracks: list[Track], path: Path, top: int = 30):
    def write(state: dict) -> Path:
        res = to_result(state, tracks)
        save_result(res, path)
        return save_markdown(res, path, top)

    return write
