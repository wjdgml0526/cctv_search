"""웹 서버. DB만 읽고 쓴다(cctv/와 cache/를 건드리지 않는다). 검색은 작업자가 돌린다.
관리 화면(/admin/costs)만 비용 장부 data/cost.sqlite를 읽기 전용으로 연다.

실행(프로젝트 폴더에서): uv run python cctv_search.py web
맥에서 보기: ssh -L 8100:127.0.0.1:8100 <서버> 후 http://127.0.0.1:8100
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.web.routes import admin, searches, uploads, videos

HERE = Path(__file__).parent

app = FastAPI(title="cctv_search")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.include_router(searches.router)
app.include_router(videos.router)
app.include_router(uploads.router)
app.include_router(admin.router)


@app.get("/")
def home() -> RedirectResponse:
    return RedirectResponse("/searches")
