"""새 검색(화면 2)과 시작한 검색의 상태."""

from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app import db

router = APIRouter()
templates = Jinja2Templates(directory=Path(__file__).parents[1] / "templates")

DEFAULT_THRESHOLD = 0.5


def group_videos(videos: list[dict]) -> list[dict]:
    """카메라 → 날짜 → 영상(시간대) 순으로 묶는다. 시작 시각을 모르는 영상은 '날짜 모름'에 둔다."""
    by_cam: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for v in videos:
        if v["start_at"]:
            start = datetime.fromisoformat(v["start_at"])
            # 녹화기 1시간 영상은 3598.9초쯤이라 그대로 더하면 00:59가 된다. 끝은 가까운 분으로 맞춘다
            end = start + timedelta(minutes=round((v["duration_s"] or 0) / 60))
            day, label = f"{start:%Y-%m-%d}", f"{start:%H:%M}–{end:%H:%M}"
        else:
            day, label = "날짜 모름", v["key"]
        by_cam[v["camera"]][day].append({"key": v["key"], "label": label})
    return [
        {"camera": cam, "days": [{"day": d, "videos": vs} for d, vs in sorted(days.items())]}
        for cam, days in sorted(by_cam.items())
    ]


def _form(request: Request, con, status: int = 200, error: str | None = None, **values) -> HTMLResponse:
    form = {"prompt": "", "videos": [], "max_photos": 0, "threshold": DEFAULT_THRESHOLD} | values
    return templates.TemplateResponse(
        request, "search_new.html",
        {"cameras": group_videos(db.list_videos(con, ready_only=True)), "form": form, "error": error},
        status_code=status,
    )


@router.get("/searches/new", response_class=HTMLResponse)
def new_search(request: Request):
    with db.opened() as con:
        return _form(request, con)


@router.post("/searches")
def create_search(
    request: Request,
    prompt: Annotated[str, Form()] = "",
    videos: Annotated[list[str], Form()] = [],  # noqa: B006 - FastAPI가 요청마다 새로 만든다
    max_photos: Annotated[str, Form()] = "0",
    threshold: Annotated[str, Form()] = str(DEFAULT_THRESHOLD),
):
    prompt = prompt.strip()
    values = {"prompt": prompt, "videos": videos, "max_photos": max_photos, "threshold": threshold}
    with db.opened() as con:
        try:
            limit, th = int(max_photos or 0), float(threshold)
        except ValueError:
            return _form(request, con, 400, "최대 장수와 점수 기준은 숫자로 넣어 주세요.", **values)
        if not prompt:
            return _form(request, con, 400, "찾을 장면을 적어 주세요.", **values)
        if not videos:
            return _form(request, con, 400, "영상을 하나 이상 골라 주세요.", **values)
        if limit < 0 or not 0 <= th <= 1:
            return _form(request, con, 400, "최대 장수는 0 이상, 점수 기준은 0~1로 넣어 주세요.", **values)
        try:
            sid = db.add_search(con, prompt, videos, limit, th)
        except ValueError as e:
            return _form(request, con, 400, str(e), **values)
    return RedirectResponse(f"/searches/{sid}", status_code=303)


def _search_or_404(con, search_id: int) -> dict:
    s = db.get_search(con, search_id)
    if s is None:
        raise HTTPException(404, "없는 검색입니다")
    return s


@router.get("/searches/{search_id}", response_class=HTMLResponse)
def show_search(request: Request, search_id: int):
    with db.opened() as con:
        s = _search_or_404(con, search_id)
    return templates.TemplateResponse(request, "search_started.html", {"s": s})


@router.get("/searches/{search_id}/status", response_class=HTMLResponse)
def search_status(request: Request, search_id: int):
    """시작됨 화면이 몇 초마다 다시 읽는 상태 칸."""
    with db.opened() as con:
        s = _search_or_404(con, search_id)
    return templates.TemplateResponse(request, "_search_status.html", {"s": s})
