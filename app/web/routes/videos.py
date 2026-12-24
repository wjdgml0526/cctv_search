"""영상 관리(화면 5): 영상마다 전처리 상태, 서버 폴더에서 영상 골라 전처리 걸기, 오류 다시 시도,
영상 지우기, 카메라별 구역 보기·다시 만들기."""

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app import db
from app.web.routes.uploads import received

router = APIRouter()
templates = Jinja2Templates(directory=Path(__file__).parents[1] / "templates")

STAGE_LABELS = {
    "motion": "움직임 찾기", "sweep": "사람·물건 찾기", "candidates": "장면 합치기",
    "track": "사진 만들기", "clip": "검색 색인", "zones": "구역 만들기", "pose": "자세 훑기",
}


def video_label(v: dict) -> str:
    if v["start_at"]:
        return f"{datetime.fromisoformat(v['start_at']):%Y-%m-%d %H:%M}"
    return Path(v["source"]).name


def video_rows(videos: list[dict], jobs: dict[str, dict[str, dict]]) -> list[dict]:
    """영상마다 단계 상태. 줄 선 단계가 없으면 ready로 판단한다(예전에 명령으로 전처리한 영상)."""
    rows = []
    for v in videos:
        js = jobs.get(v["key"], {})
        stages = []
        for stage in db.PREP_STAGES:
            j = js.get(stage)
            status = j["status"] if j else ("done" if v["ready"] else "none")
            stages.append({"stage": stage, "label": STAGE_LABELS[stage], "status": status,
                           "error": j["error"] if j else None})
        rows.append({
            "key": v["key"], "camera": v["camera"], "label": video_label(v), "ready": bool(v["ready"]),
            "stages": stages, "error": any(s["status"] == "error" for s in stages),
            "active": any(s["status"] in ("queued", "running") for s in stages) or bool(v["deleting"]),
            "deleting": bool(v["deleting"]), "uploaded": db.is_uploaded(v["source"]),
            "running": any(s["status"] == "running" for s in stages),
        })
    # 하는 중이거나 오류인 영상을 위로
    return sorted(rows, key=lambda r: (not (r["active"] or r["error"]), r["camera"], r["label"]))


def source_groups(sources: list[dict]) -> list[dict]:
    by_dir = defaultdict(list)
    for s in sources:
        p = Path(s["path"])
        start = f"{datetime.fromisoformat(s['start_at']):%Y-%m-%d %H:%M}" if s["start_at"] else None
        by_dir[str(p.parent)].append(s | {"name": p.name, "start": start, "gb": (s["size_bytes"] or 0) / 1e9})
    return [{"dir": d, "files": fs} for d, fs in sorted(by_dir.items())]


def zone_cards(videos: list[dict], zones: dict[str, dict], jobs: dict[str, dict], blocked: set[str]) -> list[dict]:
    """카메라마다 카드 하나. 영상은 있는데 구역이 없는 카메라도 보인다."""
    count: dict[str, int] = defaultdict(int)
    for v in videos:
        if not v["deleting"]:
            count[v["camera"]] += 1
    cards = []
    for cam in sorted(set(count) | set(zones)):
        z, job = zones.get(cam), jobs.get(cam)
        busy = bool(job and job["status"] in ("queued", "running"))
        cards.append({
            "camera": cam, "zone": z, "videos": count.get(cam, 0), "job": job, "busy": busy,
            "blocked": cam in blocked, "can_build": count.get(cam, 0) > 0 and not busy and cam not in blocked,
            "made": f"{datetime.fromisoformat(z['made_at']):%Y-%m-%d %H:%M}" if z and z["made_at"] else None,
        })
    return cards


def _context(con) -> dict:
    videos = db.list_videos(con)
    rows = video_rows(videos, db.prep_jobs_by_video(con))
    sources = db.new_sources(con)
    uploads = [u | {"pct": int(received(u["id"]) * 100 / u["size"])} for u in db.uploads_to_show(con)]
    cards = zone_cards(videos, db.list_zones(con), db.latest_zone_jobs(con), db.cameras_in_running_searches(con))
    active = (any(r["active"] for r in rows) or any(u["status"] == "uploaded" for u in uploads)
              or any(c["busy"] for c in cards))
    return {"rows": rows, "active": active, "uploads": uploads, "cards": cards,
            "sources": source_groups(sources), "source_count": len(sources)}


@router.get("/videos", response_class=HTMLResponse)
def videos_page(request: Request, error: str | None = None):
    with db.opened() as con:
        ctx = _context(con)
    return templates.TemplateResponse(request, "videos.html", ctx | {"error": error})


@router.get("/videos/table", response_class=HTMLResponse)
def videos_table(request: Request):
    """전처리가 도는 동안 몇 초마다 다시 읽는 표."""
    with db.opened() as con:
        ctx = _context(con)
    return templates.TemplateResponse(request, "_videos_table.html", ctx)


@router.post("/videos/register")
def register(request: Request, paths: Annotated[list[str], Form()] = []):  # noqa: B006 - FastAPI가 요청마다 새로 만든다
    with db.opened() as con:
        if not paths:
            return _error(request, con, "영상 파일을 하나 이상 골라 주세요.")
        try:
            db.register_videos(con, paths)
        except ValueError as e:
            return _error(request, con, str(e))
    return RedirectResponse("/videos", status_code=303)


@router.post("/videos/{key}/retry")
def retry(key: str):
    with db.opened() as con:
        db.retry_video(con, key)
    return RedirectResponse("/videos", status_code=303)


@router.post("/videos/{key}/delete")
def delete(request: Request, key: str):
    """지우기를 줄 세운다. 파일은 작업자가 지운다(웹은 cache/를 건드리지 않는다)."""
    with db.opened() as con:
        if why := db.request_delete(con, key):
            return _error(request, con, why)
    return RedirectResponse("/videos", status_code=303)


def _error(request: Request, con, message: str) -> HTMLResponse:
    return templates.TemplateResponse(request, "videos.html", _context(con) | {"error": message}, status_code=400)


@router.post("/zones/{camera}/rebuild")
def rebuild_zones(request: Request, camera: str):
    with db.opened() as con:
        if camera in db.cameras_in_running_searches(con):
            return _error(request, con, f"{camera} 영상으로 도는 검색이 있어 지금은 구역을 다시 만들 수 없습니다. 검색이 끝난 뒤 다시 눌러 주세요.")
        if not db.videos_of_camera(con, camera):
            return _error(request, con, f"{camera}의 영상이 없습니다.")
        db.add_zone_job(con, camera)  # 이미 줄 서 있으면 아무것도 안 한다
    return RedirectResponse("/videos", status_code=303)


@router.get("/zones/{camera}/overlay.jpg")
def zone_overlay(camera: str):
    """구역을 칠한 그림. 경로는 작업자가 zones 표에 적은 것만 보낸다."""
    with db.opened() as con:
        z = db.get_zone(con, camera)
    if not z or not z["overlay"] or not Path(z["overlay"]).is_file():
        raise HTTPException(404, "구역 그림이 없습니다")
    return FileResponse(z["overlay"], media_type="image/jpeg")
