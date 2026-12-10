"""브라우저 업로드: 영상을 8MB 조각으로 받아 이어 붙인다. 끊기면 받은 데까지 알려 주고 이어 받는다.

1. POST /uploads: 올릴 파일을 알린다. 같은 파일(이름·크기·수정 시각)로 올리다 만 업로드가 있으면 그걸 돌려준다.
2. PUT /uploads/{id}/smi: 같이 올리는 smi(작다, 한 번에).
3. PUT /uploads/{id}?offset=N: 영상 조각. N이 지금까지 받은 양과 다르면 409로 받은 양을 알려 준다.
4. 다 받으면 영상 폴더로 옮기고 uploaded로 바꾼다. 등록과 전처리는 작업자가 한다.

저장 모양
- smi가 있으면 녹화기와 같이 `<폴더>/<이름>.avi` + `<이름>.smi`. 폴더 이름이 영상 이름, 파일 이름이 카메라가 된다.
- 없으면 `<이름>-<올린 시각>.avi`. 같은 이름 파일이 여러 번 올라와도 영상 이름이 겹치지 않는다.
"""

import asyncio
import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel

from app import db

router = APIRouter()

UPLOAD_DIR = Path(os.environ.get("CCTV_UPLOAD_DIR", "/hdd/data/cctv_data/uploads"))
CHUNK_MAX = 16 * 1024 * 1024  # 브라우저는 8MB씩 보낸다
_locks: dict[str, asyncio.Lock] = {}


class NewUpload(BaseModel):
    name: str
    size: int
    last_modified: int
    smi_name: str | None = None


def parts_dir() -> Path:
    return UPLOAD_DIR / ".parts"


def part_path(upload_id: str) -> Path:
    return parts_dir() / f"{upload_id}.part"


def smi_part(upload_id: str) -> Path:
    return parts_dir() / f"{upload_id}.smi"


def received(upload_id: str) -> int:
    p = part_path(upload_id)
    return p.stat().st_size if p.exists() else 0


def final_path(name: str, with_smi: bool, now: datetime | None = None) -> Path:
    p = Path(name)
    stem, ext = re.sub(r"[^\w.-]+", "_", p.stem).strip("._") or "video", p.suffix.lower()
    stamp = f"{now or datetime.now():%Y%m%d-%H%M%S}"
    for n in range(1, 100):
        tag = stamp if n == 1 else f"{stamp}-{n}"
        out = UPLOAD_DIR / f"{stem}-{tag}" / f"{stem}{ext}" if with_smi else UPLOAD_DIR / f"{stem}-{tag}{ext}"
        if not (out.parent if with_smi else out).exists():
            return out
    raise RuntimeError("저장할 이름을 정하지 못했다")


def state(u: dict) -> dict:
    offset = received(u["id"]) if u["status"] == "uploading" else u["size"]  # 다 받으면 임시 파일은 옮겨진다
    return {"id": u["id"], "offset": offset, "size": u["size"], "status": u["status"],
            "smi_received": smi_part(u["id"]).exists() or not u["smi_name"]}


def _upload_or_404(con, upload_id: str) -> dict:
    u = db.get_upload(con, upload_id)
    if u is None:
        raise HTTPException(404, "없는 업로드입니다")
    return u


@router.post("/uploads")
def create_upload(body: NewUpload):
    if Path(body.name).suffix.lower() not in db.VIDEO_EXT:
        raise HTTPException(400, f"영상 파일만 올릴 수 있습니다({', '.join(db.VIDEO_EXT)}): {body.name}")
    if body.smi_name and Path(body.smi_name).suffix.lower() != ".smi":
        raise HTTPException(400, f"smi 파일이 아닙니다: {body.smi_name}")
    if body.size <= 0:
        raise HTTPException(400, f"빈 파일입니다: {body.name}")
    fingerprint = f"{body.name}|{body.size}|{body.last_modified}|{body.smi_name or ''}"
    with db.opened() as con:
        if u := db.find_upload(con, fingerprint):
            return state(u)
        u = {"id": uuid.uuid4().hex, "name": body.name, "size": body.size, "fingerprint": fingerprint,
             "smi_name": body.smi_name, "path": str(final_path(body.name, bool(body.smi_name)))}
        db.add_upload(con, u)
        return state(db.get_upload(con, u["id"]))


@router.get("/uploads/{upload_id}")
def get_upload(upload_id: str):
    with db.opened() as con:
        return state(_upload_or_404(con, upload_id))


@router.put("/uploads/{upload_id}/smi")
async def put_smi(upload_id: str, request: Request):
    with db.opened() as con:
        u = _upload_or_404(con, upload_id)
    if not u["smi_name"] or u["status"] != "uploading":
        raise HTTPException(409, "smi를 받을 업로드가 아닙니다")
    data = await request.body()
    if len(data) > 1024 * 1024:
        raise HTTPException(400, "smi 파일이 너무 큽니다(1MB까지)")
    parts_dir().mkdir(parents=True, exist_ok=True)
    tmp = smi_part(upload_id).with_suffix(".smi.tmp")
    tmp.write_bytes(data)
    tmp.rename(smi_part(upload_id))
    return {"smi_received": True}


@router.put("/uploads/{upload_id}")
async def put_chunk(upload_id: str, offset: int, request: Request):
    data = await request.body()
    if len(data) > CHUNK_MAX:
        raise HTTPException(400, "조각이 너무 큽니다")
    lock = _locks.setdefault(upload_id, asyncio.Lock())
    async with lock:  # 같은 업로드에 조각이 겹쳐 들어와도 차례로 붙인다
        with db.opened() as con:
            u = _upload_or_404(con, upload_id)
            if u["status"] != "uploading":
                return JSONResponse(state(u), status_code=409)
            have = received(upload_id)
            if offset != have or have + len(data) > u["size"]:
                return JSONResponse(state(u), status_code=409)  # 받은 양을 알려 주고 거기서부터 다시 받는다
            await run_in_threadpool(_append, upload_id, data)
            if received(upload_id) == u["size"]:
                if u["smi_name"] and not smi_part(upload_id).exists():
                    return JSONResponse(state(u) | {"error": "smi를 먼저 올려야 합니다"}, status_code=409)
                await run_in_threadpool(_finish, u)
                db.update_upload(con, upload_id, status="uploaded", finished_at=db.now())
                _locks.pop(upload_id, None)
            return state(db.get_upload(con, upload_id))


def _append(upload_id: str, data: bytes) -> None:
    parts_dir().mkdir(parents=True, exist_ok=True)
    with part_path(upload_id).open("ab") as f:
        f.write(data)


def _finish(u: dict) -> None:
    """임시 파일을 영상 폴더로 옮긴다. smi가 있으면 영상 옆에 같은 이름으로 둔다."""
    out = Path(u["path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if u["smi_name"]:
        shutil.move(smi_part(u["id"]), out.with_suffix(".smi"))
    shutil.move(part_path(u["id"]), out)


@router.post("/uploads/{upload_id}/cancel")
def cancel(upload_id: str):
    """올리다 멈춘 업로드는 받은 조각을, 등록에 실패한 업로드는 옮겨 둔 파일을 지운다."""
    with db.opened() as con:
        u = _upload_or_404(con, upload_id)
        if u["status"] in ("uploading", "error"):
            out = Path(u["path"])
            for p in (part_path(upload_id), smi_part(upload_id), out, out.with_suffix(".smi")):
                p.unlink(missing_ok=True)
            if u["smi_name"] and out.parent.exists() and not any(out.parent.iterdir()):
                out.parent.rmdir()
            db.update_upload(con, upload_id, status="canceled", finished_at=db.now())
    return RedirectResponse("/videos", status_code=303)
