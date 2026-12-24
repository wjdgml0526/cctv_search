"""검색 목록(화면 1), 새 검색(화면 2), 검색 진행(화면 3: 진행, 질문 카드, 판단 결과), 결과(화면 4)."""

import csv
import io
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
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


RESULTS = {"found": "찾음", "not_found": "못 찾음", "limit": "최대 장수까지 봄", "answered": "답함"}
MODES = {"one": "하나 찾기", "all": "끝까지 확인"}


def search_state(s: dict) -> tuple[str, str]:
    """(상태 글, 표시 종류). 표시 종류는 CSS 이름에 쓴다."""
    if s["status"] == "running":
        return ("답 필요", "ask") if s["asking"] else ("실행 중", "running")
    if s["status"] == "queued":
        return "대기 중", "queued"
    if s["status"] == "error":
        return "멈춤(오류)", "error"
    if s["result"] == "stopped":
        return "그만둠", "stopped"
    return f"끝남 · {RESULTS.get(s['result'], s['result'] or '')}".rstrip(" ·"), "done"


def videos_label(keys: list[str], videos: dict[str, dict]) -> list[str]:
    """카메라마다 한 줄 '카메라 · 날짜 시작–끝'. 날짜가 여러 날이면 첫날–끝날. 지운 영상은 이름만."""
    by_cam: dict[str, list] = defaultdict(list)  # 카메라 → [(시작, 끝)], 시각을 모르는 영상은 빈 목록
    gone = []
    for k in keys:
        v = videos.get(k)
        if v is None:
            gone.append(k)
            continue
        spans = by_cam[v["camera"]]
        if v["start_at"]:
            start = datetime.fromisoformat(v["start_at"])
            spans.append((start, start + timedelta(minutes=round((v["duration_s"] or 0) / 60))))
    parts = []
    for cam, spans in sorted(by_cam.items()):
        if not spans:
            parts.append(f"{cam} · 시각 모름")
            continue
        a, b = min(s for s, _ in spans), max(e for _, e in spans)
        when = f"{a:%m-%d %H:%M}–{b:%H:%M}" if a.date() == b.date() else f"{a:%m-%d %H:%M}–{b:%m-%d %H:%M}"
        parts.append(f"{cam} · {when}")
    if gone:
        parts.append(", ".join(gone))
    return parts


def error_line(error: str | None) -> str:
    """오류 글의 마지막 줄(로그 꼬리의 끝이 보통 원인이다)."""
    lines = [x.strip() for x in (error or "").splitlines() if x.strip()]
    return lines[-1] if lines else ""


def search_rows(searches: list[dict], videos: dict[str, dict]) -> list[dict]:
    rows = []
    for s in searches:
        state, kind = search_state(s)
        when = s["started_at"] or s["created_at"]
        rows.append(s | {
            "state": state, "kind": kind, "video_label": videos_label(s["videos"], videos),
            "when": f"{datetime.fromisoformat(when):%m-%d %H:%M}", "why": error_line(s["error"]) if kind == "error" else "",
        })
    return rows


def _list_context(con) -> dict:
    rows = search_rows(db.list_searches(con), {v["key"]: v for v in db.list_videos(con)})
    return {"rows": rows, "active": any(r["status"] in ("queued", "running") for r in rows),
            "asking": sum(r["kind"] == "ask" for r in rows)}


@router.get("/searches", response_class=HTMLResponse)
def list_page(request: Request):
    with db.opened() as con:
        ctx = _list_context(con)
    return templates.TemplateResponse(request, "searches.html", ctx)


@router.get("/searches/table", response_class=HTMLResponse)
def list_table(request: Request):
    """도는 검색이 있는 동안 몇 초마다 다시 읽는 표."""
    with db.opened() as con:
        ctx = _list_context(con)
    return templates.TemplateResponse(request, "_searches_table.html", ctx)


def _form(request: Request, con, status: int = 200, error: str | None = None, **values) -> HTMLResponse:
    form = {"prompt": "", "videos": [], "max_photos": 0, "threshold": DEFAULT_THRESHOLD, "engine": "rank",
            "mode": ""} | values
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
    engine: Annotated[str, Form()] = "rank",
    mode: Annotated[str, Form()] = "",
):
    prompt = prompt.strip()
    values = {"prompt": prompt, "videos": videos, "max_photos": max_photos, "threshold": threshold, "engine": engine,
              "mode": mode}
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
        if engine not in ("rank", "finder") or mode not in ("", *MODES):
            return _form(request, con, 400, "검색 방식을 다시 골라 주세요.", **values)
        if engine == "finder":
            limit, th = 0, 0.75  # 새 검색: 판단 예(1)만 강조한다
        try:
            sid = db.add_search(con, prompt, videos, limit, th, engine=engine, mode=mode or None)
        except ValueError as e:
            return _form(request, con, 400, str(e), **values)
    return RedirectResponse(f"/searches/{sid}", status_code=303)


def _search_or_404(con, search_id: int) -> dict:
    s = db.get_search(con, search_id)
    if s is None or s["deleting"]:
        raise HTTPException(404, "없는 검색입니다")
    return s


def question_card(con, s: dict) -> dict | None:
    """답을 기다리는 질문을 카드로 보여 줄 모양으로. 질문 글 속 파일 경로는 화면에서 쓸모가 없어 뺀다."""
    q = db.open_question(con, s["id"])
    if q is None:
        return None
    data, kind = q["data"] or {}, q["kind"]
    lines = [x for x in q["text"].splitlines() if not x.startswith("확인 이미지:")]
    card = q | {"lines": lines, "photos": [], "scenes": [], "camera": data.get("camera"),
                "free_text": bool(data.get("free_text")), "detail": data.get("detail") or ""}
    if kind == "hits":
        got = db.photos_by_idx(con, s["id"], data.get("photos", []))
        card["photos"] = sorted(got.values(), key=lambda x: -(x["p"] or 0))
        card["lines"] = [f"점수 기준({s['threshold']}) 이상인 사진이 {len(data.get('photos', []))}장 나왔습니다. 이 중에 찾는 장면이 있나요?"]
    elif kind == "maybe":
        groups = data.get("scenes", [])
        got = db.photos_by_idx(con, s["id"], [i for g in groups for i in g])
        # 장면마다 점수 높은 사진 4장
        card["scenes"] = [sorted((got[i] for i in g if i in got), key=lambda x: -(x["p"] or 0))[:4] for g in groups]
        card["lines"] = [f"아직 못 찾았습니다. 애매했던 장면 {len(groups)}개를 촘촘히 다시 봤습니다. 이 중에 찾는 장면이 있나요?"]
    return card


def _live_context(con, s: dict, order: str) -> dict:
    state, kind = search_state(s)
    card = question_card(con, s) if s["status"] == "running" else None
    if card:
        state, kind = "답 필요", "ask"
    return {
        "s": s, "state": state, "kind": kind, "card": card, "order": order, "modes": MODES,
        "photos": db.list_photos(con, s["id"], order), "why": error_line(s["error"]) if kind == "error" else "",
        "video_label": videos_label(s["videos"], {v["key"]: v for v in db.list_videos(con)}),
        "pct": min(100, round(s["judged"] * 100 / s["max_photos"])) if s["max_photos"] else None,
        # 질문 카드가 떠 있으면 다시 읽지 않는다(고르는 중인 체크박스가 지워지지 않게)
        "poll": s["status"] in ("queued", "running") and not card,
    }


@router.get("/searches/{search_id}", response_class=HTMLResponse)
def show_search(request: Request, search_id: int, order: str = "score"):
    with db.opened() as con:
        ctx = _live_context(con, _search_or_404(con, search_id), order)
    return templates.TemplateResponse(request, "search.html", ctx)


@router.get("/searches/{search_id}/live", response_class=HTMLResponse)
def search_live(request: Request, search_id: int, order: str = "score"):
    """도는 동안 몇 초마다 다시 읽는 진행·질문·결과."""
    with db.opened() as con:
        ctx = _live_context(con, _search_or_404(con, search_id), order)
    return templates.TemplateResponse(request, "_search_live.html", ctx)


@router.post("/searches/{search_id}/questions/{question_id}")
def answer(
    request: Request, search_id: int, question_id: int,
    choice: Annotated[int | None, Form()] = None,
    choices: Annotated[list[int], Form()] = [],  # noqa: B006 - FastAPI가 요청마다 새로 만든다
    text: Annotated[str, Form()] = "",
):
    with db.opened() as con:
        s = _search_or_404(con, search_id)
        why = db.answer_question(con, question_id, [choice] if choice is not None else choices, text=text)
        if why:
            ctx = _live_context(con, s, "score") | {"error": why}
            return templates.TemplateResponse(request, "search.html", ctx, status_code=400)
    return RedirectResponse(f"/searches/{search_id}", status_code=303)


@router.post("/searches/{search_id}/mode")
def change_mode(request: Request, search_id: int, mode: Annotated[str, Form()] = ""):
    """새 검색의 방식 바꾸기(도는 검색이 다음 계획 때 읽는다)."""
    with db.opened() as con:
        s = _search_or_404(con, search_id)
        if why := db.set_mode(con, search_id, mode):
            ctx = _live_context(con, s, "score") | {"error": why}
            return templates.TemplateResponse(request, "search.html", ctx, status_code=400)
    return RedirectResponse(f"/searches/{search_id}", status_code=303)


@router.post("/searches/{search_id}/photos/{idx}/confirm")
def confirm(request: Request, search_id: int, idx: int, back: str = ""):
    """새 검색: "이 장면이 맞아요". 하나 찾기면 검색이 여기서 끝난다."""
    with db.opened() as con:
        s = _search_or_404(con, search_id)
        if why := db.confirm_photo(con, search_id, idx):
            ctx = _live_context(con, s, "score") | {"error": why}
            return templates.TemplateResponse(request, "search.html", ctx, status_code=400)
    target = back if back.startswith(f"/searches/{search_id}") else f"/searches/{search_id}"
    return RedirectResponse(target, status_code=303)


@router.post("/searches/{search_id}/resume")
def resume(search_id: int, back: str = "/searches"):
    with db.opened() as con:
        _search_or_404(con, search_id)
        db.resume_search(con, search_id)  # 이미 다시 줄 섰으면 아무것도 안 한다
    return RedirectResponse(back if back.startswith("/searches") else "/searches", status_code=303)


@router.post("/searches/{search_id}/delete")
def delete_search(request: Request, search_id: int):
    """지우기를 줄 세운다. 작업자가 검색하면서 생긴 파일과 기록을 지운다."""
    with db.opened() as con:
        _search_or_404(con, search_id)
        if why := db.request_delete_search(con, search_id):
            return templates.TemplateResponse(request, "searches.html", _list_context(con) | {"error": why}, status_code=400)
    return RedirectResponse("/searches", status_code=303)


@router.get("/searches/{search_id}/photos/{idx}/info", response_class=HTMLResponse)
def photo_info(request: Request, search_id: int, idx: int):
    """크게 보기 창(static/viewer.js)의 정보 칸."""
    with db.opened() as con:
        s = _search_or_404(con, search_id)
        ph = db.photos_by_idx(con, search_id, [idx]).get(idx)
        if ph is None:
            raise HTTPException(404, "없는 사진입니다")
        ph = _with_folder([ph], {v["key"]: v for v in db.list_videos(con)})[0]
        ph["confirmed"] = any(c["idx"] == idx for c in db.confirmed_photos(con, search_id))
    return templates.TemplateResponse(request, "_viewer.html", {"s": s, "ph": ph})


@router.get("/searches/{search_id}/photos/{idx}")
def photo(search_id: int, idx: int):
    """판단한 사진. 경로는 작업자가 search_photos 표에 적은 것만 보낸다."""
    with db.opened() as con:
        got = db.photos_by_idx(con, search_id, [idx]).get(idx)
    if not got or not Path(got["photo"]).is_file():
        raise HTTPException(404, "사진이 없습니다")
    return FileResponse(got["photo"], media_type="image/jpeg")


# --- 결과(화면 4) ---


def _with_folder(photos: list[dict], videos: dict[str, dict]) -> list[dict]:
    """영상 폴더(원본이 있던 폴더)를 붙인다. 지운 영상은 영상 이름만."""
    out = []
    for ph in photos:
        v = videos.get(ph["video"] or "")
        out.append(ph | {"folder": str(Path(v["source"]).parent) if v else (ph["video"] or "")})
    return out


def _result_context(con, s: dict) -> dict:
    videos = {v["key"]: v for v in db.list_videos(con)}
    state, kind = search_state(s)
    return {
        "s": s, "state": state, "kind": kind, "modes": MODES,
        "confirmed": _with_folder(db.confirmed_photos(con, s["id"]), videos),
        "tracks": _with_folder(db.best_per_track(con, s["id"]), videos),
        "video_label": videos_label(s["videos"], videos),
    }


@router.get("/searches/{search_id}/result", response_class=HTMLResponse)
def result_page(request: Request, search_id: int):
    with db.opened() as con:
        ctx = _result_context(con, _search_or_404(con, search_id))
    return templates.TemplateResponse(request, "result.html", ctx)


@router.get("/searches/{search_id}/result.csv")
def result_csv(search_id: int):
    """점수순 후보(트랙마다 한 줄). 엑셀이 한글을 읽도록 BOM을 붙인다."""
    with db.opened() as con:
        ctx = _result_context(con, _search_or_404(con, search_id))
    sure = {ph["track_id"] for ph in ctx["confirmed"]}
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["순위", "점수", "시각", "영상 폴더", "트랙", "사람이 확인", "대상·조건별 답", "이유", "사진"])
    for n, ph in enumerate(ctx["tracks"], 1):
        answers = "; ".join(f"{a['name']} {a['answer']}" for a in ph["answers"])
        w.writerow([n, "" if ph["p"] is None else f"{ph['p']:.2f}", ph["label"], ph["folder"], ph["track_id"],
                    "예" if ph["track_id"] in sure else "", answers, ph["reason"], ph["photo"]])
    name = f"search-{search_id}.csv"
    return Response("\ufeff" + buf.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.get("/searches/{search_id}/confirmed.zip")
def confirmed_zip(search_id: int):
    """확인한 장면 사진. 경로는 search_photos 표에 적힌 것만 넣는다."""
    with db.opened() as con:
        _search_or_404(con, search_id)
        photos = db.confirmed_photos(con, search_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, ph in enumerate(photos, 1):
            if Path(ph["photo"]).is_file():
                label = (ph["label"] or "").replace(":", "").replace("–", "-").replace("+", "")
                z.write(ph["photo"], f"{n:02d}_{label}_{Path(ph['photo']).name}")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="search-{search_id}-confirmed.zip"'})


def _clip_response(request: Request, s_id: int, idx: int, clip, error: str | None = None) -> HTMLResponse:
    return templates.TemplateResponse(request, "_clip.html", {"sid": s_id, "idx": idx, "clip": clip, "error": error})


@router.post("/searches/{search_id}/clips/{idx}", response_class=HTMLResponse)
def request_clip(request: Request, search_id: int, idx: int):
    """영상 보기: 자르기를 줄 세우고, 다 자를 때까지 1초마다 다시 읽는 칸을 돌려준다."""
    with db.opened() as con:
        _search_or_404(con, search_id)
        got = db.request_clip(con, search_id, idx)
    if isinstance(got, str):
        return _clip_response(request, search_id, idx, None, got)
    return _clip_response(request, search_id, idx, got)


@router.get("/searches/{search_id}/clips/{idx}", response_class=HTMLResponse)
def clip_state(request: Request, search_id: int, idx: int):
    with db.opened() as con:
        clip = db.get_clip(con, search_id, idx)
    return _clip_response(request, search_id, idx, clip)


@router.get("/searches/{search_id}/clips/{idx}/video.mp4")
def clip_file(search_id: int, idx: int):
    with db.opened() as con:
        clip = db.get_clip(con, search_id, idx)
    if not clip or clip["status"] != "done" or not Path(clip["path"]).is_file():
        raise HTTPException(404, "영상이 없습니다")
    return FileResponse(clip["path"], media_type="video/mp4")
