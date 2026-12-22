"""관리 화면: 새 검색의 비용. 금액은 이 화면에서만 보인다(검색 화면에는 장면 수만).

비용 장부(cctv/finder/cost.py가 쓰는 data/cost.sqlite)를 읽기 전용으로 직접 연다.
웹은 cctv 패키지를 불러오지 않는다.
"""

import os
import sqlite3
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app import db
from app.web.routes.searches import templates

router = APIRouter()

CHARGED = "('done', 'failed', 'lost')"  # cost.py의 CHARGED와 같다


def cost_db() -> Path:
    return Path(os.environ.get("CCTV_COST_DB", "data/cost.sqlite"))


def cost_rows(path: Path) -> tuple[list[dict], dict | None]:
    """(검색마다 한 줄, 준비 비용 한 줄). 장부가 없으면 빈 목록."""
    if not path.is_file():
        return [], None
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        calls = {r["search_id"]: dict(r) for r in con.execute(
            f"""SELECT search_id, COUNT(*) AS calls,
                       COALESCE(SUM(CASE WHEN status IN {CHARGED} THEN cost_mkrw ELSE 0 END), 0) AS spent,
                       COALESCE(SUM(status = 'failed'), 0) AS failed,
                       COALESCE(SUM(CASE WHEN status = 'done' THEN photos ELSE 0 END), 0) AS photos,
                       MIN(started_at) AS first_at
                FROM calls GROUP BY search_id""")}
        gpu = {r[0]: r[1] for r in con.execute("SELECT search_id, SUM(seconds) FROM gpu GROUP BY search_id")}
        limits = {r[0]: r[1] for r in con.execute(
            """SELECT b.search_id, b.limit_mkrw + COALESCE((SELECT SUM(add_mkrw) FROM budget_raises r
                                                            WHERE r.search_id = b.search_id), 0)
               FROM budgets b""")}
    finally:
        con.close()
    blank = {"calls": 0, "spent": 0, "failed": 0, "photos": 0, "first_at": None}
    rows = [
        blank | calls.get(sid, {}) | {"search_id": sid, "limit": limits.get(sid), "gpu_s": gpu.get(sid) or 0.0}
        for sid in sorted({*calls, *limits, *gpu} - {None}, reverse=True)
    ]
    prep = None
    if None in calls or None in gpu:
        prep = blank | calls.get(None, {}) | {"search_id": None, "limit": None, "gpu_s": gpu.get(None) or 0.0}
    return rows, prep


@router.get("/admin/costs", response_class=HTMLResponse)
def costs(request: Request):
    rows, prep = cost_rows(cost_db())
    with db.opened() as con:
        prompts = {f"web-{s['id']}": s["prompt"] for s in db.list_searches(con)}
    for r in rows:
        r["prompt"] = prompts.get(r["search_id"], "")
    return templates.TemplateResponse(request, "admin_costs.html", {"rows": rows, "prep": prep, "path": str(cost_db())})
