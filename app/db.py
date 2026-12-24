"""웹과 작업자가 함께 쓰는 SQLite DB.

1단계는 파일 하나(data/app.sqlite)로 쓴다. 2단계에서 Postgres로 옮길 때 이 파일만 고치도록,
SQL은 두 DB가 다 받는 문법으로 쓰고 DB를 다루는 코드는 여기에만 둔다.
웹은 cctv/를 불러오지 않으므로 이 파일도 cctv/를 불러오지 않는다.

표
- videos: 등록한 영상. ready=1이면 전처리(구역까지)가 끝나 검색에 쓸 수 있다.
  작업자가 cache/를 훑어 채우고, 영상 관리에서 고른 영상은 웹이 ready=0으로 넣는다(웹은 cache/를 읽지 않는다).
  deleting=1이면 웹에서 지우기를 눌렀다. 작업자가 파일을 지우고 줄을 뺀다.
- sources: 작업자가 서버 폴더에서 찾은 영상 파일. 영상 관리의 "서버 폴더에서 고르기" 목록이다.
- prep_jobs: 영상 하나의 전처리 단계 하나 = 한 줄. 앞 단계가 끝난 것만 작업자가 가져간다.
- uploads: 브라우저로 올리는 영상 하나 = 한 줄. 웹이 조각을 받아 다 받으면 uploaded로 바꾸고,
  작업자가 영상을 등록해 registered로 바꾼다.
- zones: 카메라별 구역(이름 목록, 만든 날짜, 그림 경로). 작업자가 구역 폴더를 훑어 채운다.
- zone_jobs: 구역 다시 만들기 하나 = 한 줄. 웹이 넣고 작업자가 한 번에 하나씩 돌린다.
- searches: 검색 하나 = 한 줄. 웹이 queued로 넣고, 작업자가 running으로 바꿔 가져간다.
  도는 동안 작업자가 상태 파일을 읽어 본 장수·기준 이상 장수·토큰·답을 기다리는 질문을 적는다.
  deleting=1이면 웹에서 지우기를 눌렀다. 작업자가 검색하며 생긴 파일을 지우고 줄을 뺀다.
- questions: 검색이 사람에게 묻는 질문 하나 = 한 줄. 작업자가 질문 파일을 옮겨 오고, 웹이 답을 적으면
  작업자가 답 파일을 써서 검색이 이어 간다. 명령(scripts.answer)으로 답한 것도 작업자가 옮겨 온다.
- search_photos: 검색이 판단한 사진 하나 = 한 줄. 작업자가 상태 파일에서 옮겨 온다. 진행 화면의 결과 목록이다.
- clips: 결과 화면에서 "영상 보기"를 누른 장면 하나 = 한 줄. 웹이 넣고 작업자가 원본에서 20초를 잘라 둔다.

검색 방식(searches.engine): rank는 예전 검색(scripts.search_run --resume), finder는 새 검색(cctv.finder.run).
새 검색은 작업자가 view.json을 읽어 같은 표(searches, questions, search_photos)에 옮긴다. search_photos의
track_id 칸에는 장면 번호를, p에는 판단(예 1, 모름 0.5, 아니오 0)을 적는다. 비용은 이 DB에 두지 않는다
(cctv/finder/cost.py의 data/cost.sqlite, 관리 화면에서만 본다).
"""

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

DB_PATH = Path(os.environ.get("CCTV_DB", "data/app.sqlite"))

# 전처리 단계(scripts.prep_run의 단계 이름). 구역까지 끝나야 전처리가 끝난 것이다(검색할 수 있다).
# 자세(pose)는 그 뒤에 이어 만든다. 검색 가능 여부에는 넣지 않는다(없으면 새 검색이 scan_pose로 훑는다)
PREP_STAGES = ("motion", "sweep", "candidates", "track", "clip", "zones", "pose")
AFTER_READY = ("pose",)  # 검색 가능한 영상에도 빠져 있으면 세우는 단계
# 영상 파일로 보는 확장자(서버 폴더 훑기, 업로드)
VIDEO_EXT = (".avi", ".mp4", ".mkv", ".mov")
# 브라우저로 올린 영상을 두는 폴더. 서버 폴더 훑기가 보는 폴더 안이다.
# 웹(받기)과 작업자(지우기)가 같이 쓴다. 여기 있는 원본만 영상을 지울 때 같이 지운다
UPLOAD_DIR = Path(os.environ.get("CCTV_UPLOAD_DIR", "/hdd/data/cctv_data/uploads"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    key         TEXT PRIMARY KEY,   -- 영상 이름(cctv.video.video_key). 녹화기 영상은 폴더 이름
    camera      TEXT NOT NULL,      -- 카메라 이름(cctv.video.camera_key)
    source      TEXT NOT NULL,      -- 원본 영상 경로
    start_at    TEXT,               -- 녹화 시작 시각(ISO). 알 수 없으면 NULL
    duration_s  REAL,
    tracks_file TEXT NOT NULL,      -- 검색에 넘길 트랙 파일(전처리 전에도 정해진 경로)
    ready       INTEGER NOT NULL DEFAULT 0,
    updated_at  TEXT NOT NULL,
    deleting    INTEGER NOT NULL DEFAULT 0  -- 지우기를 눌렀다(작업자가 지울 때까지 1)
);
CREATE TABLE IF NOT EXISTS sources (
    path        TEXT PRIMARY KEY,   -- 서버의 영상 파일 경로
    key         TEXT NOT NULL,      -- 등록하면 쓸 영상 이름
    camera      TEXT NOT NULL,
    start_at    TEXT,
    size_bytes  INTEGER,
    conflict    TEXT,               -- 고를 수 없는 이유(이름이 다른 영상과 겹침 등)
    found_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prep_jobs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    video_key   TEXT NOT NULL,
    seq         INTEGER NOT NULL,   -- PREP_STAGES 안의 순서
    stage       TEXT NOT NULL,
    status      TEXT NOT NULL,      -- queued / running / done / error
    log_path    TEXT,
    error       TEXT,
    created_at  TEXT NOT NULL,
    started_at  TEXT,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS uploads (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,      -- 올린 파일 이름
    size        INTEGER NOT NULL,
    fingerprint TEXT NOT NULL,      -- 이름·크기·수정 시각. 같은 파일을 다시 고르면 이어 올린다
    smi_name    TEXT,               -- 같이 올린 smi 파일 이름(없으면 NULL)
    path        TEXT NOT NULL,      -- 다 받으면 둘 영상 경로
    status      TEXT NOT NULL,      -- uploading / uploaded / registered / error / canceled
    error       TEXT,
    created_at  TEXT NOT NULL,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS zones (
    camera      TEXT PRIMARY KEY,
    names       TEXT NOT NULL,      -- 구역 이름 목록(JSON)
    model       TEXT,
    made_at     TEXT,               -- 구역 파일을 만든 시각
    overlay     TEXT                -- 구역을 칠한 그림 경로
);
CREATE TABLE IF NOT EXISTS zone_jobs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    camera      TEXT NOT NULL,
    status      TEXT NOT NULL,      -- queued / running / done / error
    backup      TEXT,               -- 다시 만들기 전에 보관한 폴더. 실패하면 여기서 되돌린다
    log_path    TEXT,
    error       TEXT,
    created_at  TEXT NOT NULL,
    started_at  TEXT,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS searches (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt      TEXT NOT NULL,
    videos      TEXT NOT NULL,      -- 고른 영상 key 목록(JSON)
    tracks      TEXT NOT NULL,      -- 넣을 때의 트랙 파일 목록(JSON)
    max_photos  INTEGER NOT NULL,   -- 판단할 최대 장수(--limit), 0이면 제한 없음
    threshold   REAL NOT NULL,      -- 사람에게 묻는 점수 기준
    status      TEXT NOT NULL,      -- queued / running / done / error
    result      TEXT,               -- 검색이 끝난 방식(found / not_found / stopped / limit)
    model       TEXT,               -- 작업자가 시작할 때 채운다
    state_path  TEXT,               -- 이어 하기 상태 파일(.state.json)
    log_path    TEXT,
    error       TEXT,
    created_at  TEXT NOT NULL,
    started_at  TEXT,
    finished_at TEXT,
    judged      INTEGER NOT NULL DEFAULT 0,  -- 판단한 사진 수(다시 본 촘촘한 사진은 세지 않는다)
    hits        INTEGER NOT NULL DEFAULT 0,  -- 점수 기준 이상인 사진 수
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,  -- 화면에 보여 주지 않는 사용량 기록
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    asking      TEXT,               -- 답을 기다리는 질문 파일. 없으면 NULL
    tier        INTEGER             -- 지금 보는 점수 묶음(1부터)
);
CREATE TABLE IF NOT EXISTS questions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    search_id   INTEGER NOT NULL,
    path        TEXT NOT NULL UNIQUE,  -- 질문 파일. 답 파일은 같은 이름의 .answer.json
    kind        TEXT,               -- zone / hits / maybe / budget / failed ...
    text        TEXT NOT NULL,
    options     TEXT NOT NULL,      -- 선택지(JSON)
    multi       INTEGER NOT NULL,
    defaults    TEXT,               -- 미리 고른 번호들(JSON)
    data        TEXT,               -- 화면에 보여 줄 것: 카메라, 사진 번호(JSON)
    answer      TEXT,               -- 고른 번호들(JSON). 답하기 전에는 NULL
    answered_by TEXT,               -- web / command
    written     INTEGER NOT NULL DEFAULT 0,  -- 답 파일을 썼다
    asked_at    TEXT NOT NULL,
    answered_at TEXT
);
CREATE TABLE IF NOT EXISTS search_photos (
    search_id   INTEGER NOT NULL,
    idx         INTEGER NOT NULL,   -- 상태 파일 items의 번호(질문의 사진 번호와 같다)
    seq         INTEGER NOT NULL,   -- 들어온 순서
    track_id    TEXT NOT NULL,
    photo       TEXT NOT NULL,      -- 사진 경로
    p           REAL,               -- 점수 0~1. 판단 실패면 NULL
    reason      TEXT,
    answers     TEXT,               -- 대상·조건별 답(JSON)
    label       TEXT,               -- 시각(실제 시각, 모르면 경과 시간)
    dense       INTEGER NOT NULL DEFAULT 0,  -- 애매한 장면을 촘촘히 다시 본 사진
    video       TEXT,               -- 영상 이름(videos.key)
    start_ms    REAL,               -- 트랙 시작·끝(영상 안 시각). 영상 자를 위치를 여기서 구한다
    end_ms      REAL,
    PRIMARY KEY (search_id, idx)
);
CREATE TABLE IF NOT EXISTS clips (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    search_id   INTEGER NOT NULL,
    idx         INTEGER NOT NULL,   -- search_photos.idx
    source      TEXT NOT NULL,      -- 원본 영상
    start_s     REAL NOT NULL,      -- 원본에서 자르기 시작할 곳(초)
    length_s    REAL NOT NULL,
    path        TEXT,               -- 자른 mp4
    status      TEXT NOT NULL,      -- queued / running / done / error
    error       TEXT,
    created_at  TEXT NOT NULL,
    finished_at TEXT,
    UNIQUE (search_id, idx)
);
"""

# 처음 만든 표에 나중에 더한 칸: (표, 칸, 정의)
ADDED_COLUMNS = [
    ("videos", "deleting", "INTEGER NOT NULL DEFAULT 0"),
    ("searches", "judged", "INTEGER NOT NULL DEFAULT 0"),
    ("searches", "hits", "INTEGER NOT NULL DEFAULT 0"),
    ("searches", "prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("searches", "completion_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("searches", "asking", "TEXT"),
    ("searches", "tier", "INTEGER"),
    ("search_photos", "video", "TEXT"),
    ("search_photos", "start_ms", "REAL"),
    ("search_photos", "end_ms", "REAL"),
    ("searches", "engine", "TEXT NOT NULL DEFAULT 'rank'"),  # rank / finder
    ("searches", "mode", "TEXT"),  # 새 검색 방식: one / all / NULL(계획 LLM이 정함). 사람이 바꾸면 여기에 적는다
    ("searches", "summary", "TEXT"),  # 새 검색 결과 요약
    ("searches", "coverage", "TEXT"),  # 새 검색 본 범위(JSON)
    ("searches", "finder_dir", "TEXT"),  # 새 검색 폴더(outputs/finder/web-<번호>)
    ("searches", "deleting", "INTEGER NOT NULL DEFAULT 0"),  # 지우기를 눌렀다
    ("search_photos", "shown", "INTEGER NOT NULL DEFAULT 0"),  # 검색이 사람에게 보여 준 후보
    ("search_photos", "confirmed", "INTEGER NOT NULL DEFAULT 0"),  # 사람이 "이 장면이 맞다"고 했다(새 검색)
    ("questions", "answer_text", "TEXT"),  # 글로 받은 답(새 검색의 질문)
]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def connect(path: Path | None = None) -> sqlite3.Connection:
    """표가 없으면 만든다. WAL과 busy_timeout으로 웹과 작업자가 동시에 써도 잠깐 기다렸다 쓴다."""
    path = path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=10, autocommit=True)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    _migrate(con)
    return con


def _migrate(con: sqlite3.Connection) -> None:
    """처음 만든 표에 나중에 더한 칸을 붙인다."""
    cols = {r["name"] for r in con.execute("PRAGMA table_info(videos)")}
    if "ready" not in cols:
        # 이 칸이 생기기 전의 videos는 전처리가 끝난 영상만 담았다
        con.execute("ALTER TABLE videos ADD COLUMN ready INTEGER NOT NULL DEFAULT 1")
    for table, col, decl in ADDED_COLUMNS:
        if col not in {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")


@contextmanager
def opened(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """with 블록이 끝나면 닫는다(sqlite3 연결의 with는 닫지 않는다)."""
    con = connect(path)
    try:
        yield con
    finally:
        con.close()


@contextmanager
def transaction(con: sqlite3.Connection) -> Iterator[None]:
    """안의 쓰기를 한꺼번에 반영하거나 하나도 반영하지 않는다(autocommit 연결이라 직접 연다)."""
    con.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        con.execute("ROLLBACK")
        raise
    con.execute("COMMIT")


def _search(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    d["videos"], d["tracks"] = json.loads(d["videos"]), json.loads(d["tracks"])
    d["coverage"] = json.loads(d["coverage"]) if d.get("coverage") else None
    return d


# --- videos ---


def upsert_videos(con: sqlite3.Connection, videos: list[dict]) -> None:
    """ready를 주지 않으면 1(전처리 끝남)로 본다."""
    con.executemany(
        """INSERT INTO videos (key, camera, source, start_at, duration_s, tracks_file, ready, updated_at)
           VALUES (:key, :camera, :source, :start_at, :duration_s, :tracks_file, :ready, :updated_at)
           ON CONFLICT (key) DO UPDATE SET camera = excluded.camera, source = excluded.source,
               start_at = excluded.start_at, duration_s = excluded.duration_s,
               tracks_file = excluded.tracks_file, ready = excluded.ready, updated_at = excluded.updated_at""",
        [{"ready": 1} | v | {"updated_at": now()} for v in videos],
    )


def list_videos(con: sqlite3.Connection, ready_only: bool = False) -> list[dict]:
    where = "WHERE ready = 1 AND deleting = 0" if ready_only else ""
    return [dict(r) for r in con.execute(f"SELECT * FROM videos {where} ORDER BY camera, start_at, key")]


def get_video(con: sqlite3.Connection, key: str) -> dict | None:
    row = con.execute("SELECT * FROM videos WHERE key = ?", (key,)).fetchone()
    return dict(row) if row else None


def set_ready(con: sqlite3.Connection, key: str, ready: bool, duration_s: float | None = None) -> None:
    con.execute(
        "UPDATE videos SET ready = ?, duration_s = COALESCE(?, duration_s), updated_at = ? WHERE key = ?",
        (int(ready), duration_s, now(), key),
    )


def is_uploaded(source: str, upload_dir: Path | None = None) -> bool:
    """브라우저로 올린 원본인가(경로만 본다. 파일을 읽지 않는다)."""
    up = upload_dir or UPLOAD_DIR
    return Path(source).is_relative_to(up) and Path(source) != up


def request_delete(con: sqlite3.Connection, key: str) -> str | None:
    """지우기를 줄 세운다. 지금 지울 수 없으면 그 이유를 돌려준다.

    막는 경우: 그 영상으로 도는(기다리는 것 포함) 검색이 있다(전처리 결과를 읽는다),
    전처리 단계가 진행 중이다(파일을 쓰고 있다), 그 카메라의 구역을 다시 만드는 중이다(원본을 읽는다).
    기다리는 전처리 단계는 지운다.
    """
    with transaction(con):
        v = con.execute("SELECT * FROM videos WHERE key = ?", (key,)).fetchone()
        if v is None:
            return f"{key} 영상이 없습니다."
        if v["deleting"]:
            return None
        for r in con.execute("SELECT id, videos FROM searches WHERE status IN ('queued', 'running') AND deleting = 0"):
            if key in json.loads(r["videos"]):
                return f"이 영상으로 도는 검색(#{r['id']})이 있어 지금은 지울 수 없습니다. 검색이 끝난 뒤 다시 눌러 주세요."
        if con.execute("SELECT 1 FROM prep_jobs WHERE video_key = ? AND status = 'running'", (key,)).fetchone():
            return "전처리가 진행 중이라 지금은 지울 수 없습니다. 지금 단계가 끝난 뒤 다시 눌러 주세요."
        if con.execute(
            "SELECT 1 FROM zone_jobs WHERE camera = ? AND status IN ('queued', 'running')", (v["camera"],)
        ).fetchone():
            return f"{v['camera']} 구역을 다시 만드는 중이라 지금은 지울 수 없습니다. 끝난 뒤 다시 눌러 주세요."
        con.execute("DELETE FROM prep_jobs WHERE video_key = ? AND status = 'queued'", (key,))
        con.execute("UPDATE videos SET deleting = 1, updated_at = ? WHERE key = ?", (now(), key))
    return None


def videos_to_delete(con: sqlite3.Connection) -> list[dict]:
    return [dict(r) for r in con.execute("SELECT * FROM videos WHERE deleting = 1 ORDER BY updated_at")]


def forget_video(con: sqlite3.Connection, key: str, source_removed: bool) -> None:
    """파일을 지운 영상의 줄을 뺀다. 원본까지 지웠으면 서버 폴더 목록에서도 뺀다."""
    with transaction(con):
        v = con.execute("SELECT source FROM videos WHERE key = ?", (key,)).fetchone()
        con.execute("DELETE FROM prep_jobs WHERE video_key = ?", (key,))
        con.execute("DELETE FROM videos WHERE key = ?", (key,))
        if v and source_removed:
            con.execute("DELETE FROM sources WHERE path = ?", (v["source"],))


# --- sources ---


def set_sources(con: sqlite3.Connection, sources: list[dict]) -> None:
    """작업자가 서버 폴더를 훑은 결과로 통째로 바꾼다."""
    with transaction(con):
        con.execute("DELETE FROM sources")
        con.executemany(
            """INSERT INTO sources (path, key, camera, start_at, size_bytes, conflict, found_at)
               VALUES (:path, :key, :camera, :start_at, :size_bytes, :conflict, :found_at)""",
            [{"conflict": None} | s | {"found_at": now()} for s in sources],
        )


def new_sources(con: sqlite3.Connection) -> list[dict]:
    """아직 등록하지 않은 영상 파일. 같은 파일이 이미 videos에 있으면 빼고,
    이름만 같은 다른 영상이 있으면 고를 수 없는 이유를 단다."""
    used = {r["key"] for r in con.execute("SELECT key FROM videos")}
    out = []
    for r in con.execute("SELECT * FROM sources WHERE path NOT IN (SELECT source FROM videos) ORDER BY path"):
        s = dict(r)
        if s["key"] in used and not s["conflict"]:
            s["conflict"] = f"같은 이름({s['key']})의 영상이 이미 있다"
        out.append(s)
    return out


def register_videos(con: sqlite3.Connection, paths: list[str]) -> list[str]:
    """고른 파일을 videos(ready=0)에 넣고 전처리 단계를 모두 줄 세운다. 넣은 영상 key들."""
    added = []
    with transaction(con):
        for path in dict.fromkeys(paths):
            s = con.execute("SELECT * FROM sources WHERE path = ?", (path,)).fetchone()
            if s is None:
                raise ValueError(f"서버 폴더 목록에 없는 파일이다: {path}")
            if s["conflict"]:
                raise ValueError(f"{path}: {s['conflict']}")
            if con.execute("SELECT 1 FROM videos WHERE key = ?", (s["key"],)).fetchone():
                raise ValueError(f"{path}: 같은 이름({s['key']})의 영상이 이미 있다")
            con.execute(
                """INSERT INTO videos (key, camera, source, start_at, duration_s, tracks_file, ready, updated_at)
                   VALUES (?, ?, ?, ?, NULL, ?, 0, ?)""",
                (s["key"], s["camera"], path, s["start_at"], f"cache/candidates/{s['key']}/tracks.json", now()),
            )
            con.executemany(
                "INSERT INTO prep_jobs (video_key, seq, stage, status, created_at) VALUES (?, ?, ?, 'queued', ?)",
                [(s["key"], i, stage, now()) for i, stage in enumerate(PREP_STAGES)],
            )
            added.append(s["key"])
    return added


def add_source(con: sqlite3.Connection, source: dict) -> None:
    """한 파일만 sources에 넣는다(다 올라간 파일을 바로 등록할 때)."""
    con.execute(
        """INSERT INTO sources (path, key, camera, start_at, size_bytes, conflict, found_at)
           VALUES (:path, :key, :camera, :start_at, :size_bytes, :conflict, :found_at)
           ON CONFLICT (path) DO UPDATE SET key = excluded.key, camera = excluded.camera,
               start_at = excluded.start_at, size_bytes = excluded.size_bytes, conflict = excluded.conflict""",
        {"conflict": None} | source | {"found_at": now()},
    )


# --- uploads ---


def find_upload(con: sqlite3.Connection, fingerprint: str) -> dict | None:
    """같은 파일로 올리다 만 업로드."""
    row = con.execute(
        "SELECT * FROM uploads WHERE fingerprint = ? AND status = 'uploading' ORDER BY created_at DESC LIMIT 1",
        (fingerprint,),
    ).fetchone()
    return dict(row) if row else None


def add_upload(con: sqlite3.Connection, upload: dict) -> None:
    con.execute(
        """INSERT INTO uploads (id, name, size, fingerprint, smi_name, path, status, created_at)
           VALUES (:id, :name, :size, :fingerprint, :smi_name, :path, 'uploading', :created_at)""",
        {"smi_name": None} | upload | {"created_at": now()},
    )


def get_upload(con: sqlite3.Connection, upload_id: str) -> dict | None:
    row = con.execute("SELECT * FROM uploads WHERE id = ?", (upload_id,)).fetchone()
    return dict(row) if row else None


def update_upload(con: sqlite3.Connection, upload_id: str, **fields) -> None:
    cols = ", ".join(f"{k} = ?" for k in fields)
    con.execute(f"UPDATE uploads SET {cols} WHERE id = ?", (*fields.values(), upload_id))


def uploads_to_show(con: sqlite3.Connection) -> list[dict]:
    """영상 관리에 보일 업로드: 올리다 멈춤, 등록 기다림, 등록 실패."""
    return [dict(r) for r in con.execute(
        "SELECT * FROM uploads WHERE status IN ('uploading', 'uploaded', 'error') ORDER BY created_at"
    )]


# --- zones ---


def set_zones(con: sqlite3.Connection, zones: list[dict]) -> None:
    """작업자가 구역 폴더를 훑은 결과로 통째로 바꾼다."""
    with transaction(con):
        con.execute("DELETE FROM zones")
        con.executemany(
            """INSERT INTO zones (camera, names, model, made_at, overlay)
               VALUES (:camera, :names, :model, :made_at, :overlay)""",
            [z | {"names": json.dumps(z["names"], ensure_ascii=False)} for z in zones],
        )


def list_zones(con: sqlite3.Connection) -> dict[str, dict]:
    return {r["camera"]: dict(r) | {"names": json.loads(r["names"])} for r in con.execute("SELECT * FROM zones")}


def get_zone(con: sqlite3.Connection, camera: str) -> dict | None:
    return list_zones(con).get(camera)


def add_zone_job(con: sqlite3.Connection, camera: str) -> int | None:
    """구역 다시 만들기를 줄 세운다. 그 카메라에 이미 줄 선 작업이 있으면 None."""
    with transaction(con):
        if con.execute(
            "SELECT 1 FROM zone_jobs WHERE camera = ? AND status IN ('queued', 'running')", (camera,)
        ).fetchone():
            return None
        return con.execute(
            "INSERT INTO zone_jobs (camera, status, created_at) VALUES (?, 'queued', ?)", (camera, now())
        ).lastrowid


def claim_zone_job(con: sqlite3.Connection) -> dict | None:
    row = con.execute(
        """UPDATE zone_jobs SET status = 'running', started_at = ?, error = NULL
           WHERE id = (SELECT id FROM zone_jobs WHERE status = 'queued' ORDER BY id LIMIT 1)
           RETURNING *""",
        (now(),),
    ).fetchone()
    return dict(row) if row else None


def update_zone_job(con: sqlite3.Connection, job_id: int, **fields) -> None:
    cols = ", ".join(f"{k} = ?" for k in fields)
    con.execute(f"UPDATE zone_jobs SET {cols} WHERE id = ?", (*fields.values(), job_id))


def requeue_running_zone_jobs(con: sqlite3.Connection) -> int:
    """작업자가 다시 떴을 때 하다 만 작업을 다시 한다. 보관한 폴더(backup)는 그대로 둔다."""
    return con.execute("UPDATE zone_jobs SET status = 'queued', started_at = NULL WHERE status = 'running'").rowcount


def latest_zone_jobs(con: sqlite3.Connection) -> dict[str, dict]:
    """카메라마다 가장 최근 작업."""
    out: dict[str, dict] = {}
    for r in con.execute("SELECT * FROM zone_jobs ORDER BY id"):
        out[r["camera"]] = dict(r)
    return out


def cameras_in_running_searches(con: sqlite3.Connection) -> set[str]:
    """도는 검색이 쓰는 영상의 카메라들. 검색은 구역 이름을 저장해 두고 쓰므로, 도는 동안 구역을 바꾸면 안 된다."""
    keys = {k for r in con.execute("SELECT videos FROM searches WHERE status = 'running'") for k in json.loads(r["videos"])}
    if not keys:
        return set()
    rows = con.execute(f"SELECT DISTINCT camera FROM videos WHERE key IN ({','.join('?' * len(keys))})", list(keys))
    return {r["camera"] for r in rows}


def videos_of_camera(con: sqlite3.Connection, camera: str) -> list[dict]:
    """지우는 중인 영상은 뺀다."""
    return [dict(r) for r in con.execute(
        "SELECT * FROM videos WHERE camera = ? AND deleting = 0 ORDER BY start_at, key", (camera,)
    )]


# --- prep_jobs ---


def claim_prep_job(con: sqlite3.Connection) -> dict | None:
    """앞 단계가 모두 끝난 queued 단계 중 가장 먼저 들어온 것을 running으로 바꿔 가져온다.
    AFTER_READY 단계(자세)는 맨 뒤로 미룬다: 새 영상이 검색 가능해지는 것을 자세 채우기가 막지 않게."""
    late = ", ".join("?" * len(AFTER_READY))
    row = con.execute(
        f"""UPDATE prep_jobs SET status = 'running', started_at = ?, error = NULL
           WHERE id = (
               SELECT j.id FROM prep_jobs j
               WHERE j.status = 'queued' AND NOT EXISTS (
                   SELECT 1 FROM prep_jobs p
                   WHERE p.video_key = j.video_key AND p.seq < j.seq AND p.status != 'done')
               ORDER BY j.stage IN ({late}), j.id LIMIT 1)
           RETURNING *""",
        (now(), *AFTER_READY),
    ).fetchone()
    return dict(row) if row else None


def update_prep_job(con: sqlite3.Connection, job_id: int, **fields) -> None:
    cols = ", ".join(f"{k} = ?" for k in fields)
    con.execute(f"UPDATE prep_jobs SET {cols} WHERE id = ?", (*fields.values(), job_id))


def requeue_running_prep(con: sqlite3.Connection) -> int:
    """작업자가 다시 떴을 때, 하다 만 단계를 처음부터 다시 하게 한다."""
    return con.execute("UPDATE prep_jobs SET status = 'queued', started_at = NULL WHERE status = 'running'").rowcount


def prep_jobs_by_video(con: sqlite3.Connection) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for r in con.execute("SELECT * FROM prep_jobs ORDER BY id"):
        out.setdefault(r["video_key"], {})[r["stage"]] = dict(r)  # 같은 단계가 또 있으면 나중 것
    return out


def ensure_prep_jobs(con: sqlite3.Connection) -> list[str]:
    """전처리가 안 끝난 영상에 줄 서 있지 않은 단계를 세운다. 세운 영상 key들.

    예: 트랙은 있는데 그 카메라의 구역 파일이 없는 영상, 단계가 새로 생겨(clip) 그 결과만 없는 영상.
    검색 가능한 영상(ready=1)에는 AFTER_READY 단계(자세)만 세운다. 이미 만든 단계는 prep_run이 건너뛴다.
    """
    have: dict[str, set[str]] = {}
    for r in con.execute("SELECT video_key, stage FROM prep_jobs"):
        have.setdefault(r["video_key"], set()).add(r["stage"])
    new = [
        (r["key"], i, stage, now())
        for r in con.execute("SELECT key, ready FROM videos WHERE ready = 0 OR deleting = 0")
        for i, stage in enumerate(PREP_STAGES)
        if stage not in have.get(r["key"], set()) and (not r["ready"] or stage in AFTER_READY)
    ]
    con.executemany(
        "INSERT INTO prep_jobs (video_key, seq, stage, status, created_at) VALUES (?, ?, ?, 'queued', ?)",
        new,
    )
    return sorted({k for k, *_ in new})


def retry_video(con: sqlite3.Connection, key: str) -> int:
    """오류가 난 단계를 다시 줄 세운다. 다시 세운 단계 수."""
    return con.execute(
        "UPDATE prep_jobs SET status = 'queued', error = NULL, finished_at = NULL WHERE video_key = ? AND status = 'error'",
        (key,),
    ).rowcount


# --- searches ---


def add_search(con: sqlite3.Connection, prompt: str, video_keys: list[str], max_photos: int, threshold: float,
               engine: str = "rank", mode: str | None = None) -> int:
    """고른 영상의 트랙 파일을 넣을 때 정해 둔다. 없는 영상이 있으면 ValueError."""
    keys = list(dict.fromkeys(video_keys))
    rows = {
        r["key"]: r["tracks_file"]
        for r in con.execute(
            f"SELECT key, tracks_file FROM videos WHERE ready = 1 AND deleting = 0 AND key IN ({','.join('?' * len(keys))})", keys
        )
    }
    if missing := [k for k in keys if k not in rows]:
        raise ValueError(f"전처리가 끝난 영상이 아니다: {', '.join(missing)}")
    if engine not in ("rank", "finder"):
        raise ValueError(f"없는 검색 방식: {engine}")
    cur = con.execute(
        """INSERT INTO searches (prompt, videos, tracks, max_photos, threshold, status, created_at, engine, mode)
           VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?)""",
        (prompt, json.dumps(keys, ensure_ascii=False), json.dumps([rows[k] for k in keys]), max_photos, threshold, now(),
         engine, mode or None),
    )
    return cur.lastrowid


def set_mode(con: sqlite3.Connection, search_id: int, mode: str) -> str | None:
    """새 검색의 방식을 바꾼다(도는 검색이 다음 계획 때 읽는다). 못 하면 이유."""
    if mode not in ("one", "all"):
        return "없는 방식입니다."
    n = con.execute("UPDATE searches SET mode = ? WHERE id = ? AND engine = 'finder' AND status IN ('queued', 'running')",
                    (mode, search_id)).rowcount
    return None if n else "끝났거나 새 검색이 아닙니다."


def get_search(con: sqlite3.Connection, search_id: int) -> dict | None:
    return _search(con.execute("SELECT * FROM searches WHERE id = ?", (search_id,)).fetchone())


def claim_search(con: sqlite3.Connection) -> dict | None:
    """가장 먼저 들어온 queued 검색을 running으로 바꿔 가져온다.

    상태를 바꾸는 UPDATE 하나로 고르고 가져가므로, 작업자가 여럿이어도 한 검색은 한 작업자만 받는다.
    """
    row = con.execute(
        """UPDATE searches SET status = 'running', started_at = ?
           WHERE id = (SELECT id FROM searches WHERE status = 'queued' AND deleting = 0 ORDER BY id LIMIT 1)
           RETURNING *""",
        (now(),),
    ).fetchone()
    return _search(row)


def running_searches(con: sqlite3.Connection) -> list[dict]:
    return [_search(r) for r in con.execute("SELECT * FROM searches WHERE status = 'running' ORDER BY id")]


def update_search(con: sqlite3.Connection, search_id: int, **fields) -> None:
    cols = ", ".join(f"{k} = ?" for k in fields)
    con.execute(f"UPDATE searches SET {cols} WHERE id = ?", (*fields.values(), search_id))


def list_searches(con: sqlite3.Connection) -> list[dict]:
    """검색 목록 순서: 답 필요 → 실행 중·대기 중 → 나머지는 최근 것부터. 지우는 중인 검색은 뺀다."""
    rows = con.execute(
        """SELECT * FROM searches WHERE deleting = 0 ORDER BY
               CASE WHEN status = 'running' AND asking IS NOT NULL THEN 0
                    WHEN status IN ('running', 'queued') THEN 1 ELSE 2 END,
               id DESC"""
    )
    return [_search(r) for r in rows]


def resume_search(con: sqlite3.Connection, search_id: int) -> bool:
    """오류로 멈춘 검색을 다시 줄 세운다. 상태 파일이 있으면 작업자가 멈춘 곳부터 이어 간다."""
    return con.execute(
        """UPDATE searches SET status = 'queued', error = NULL, result = NULL, finished_at = NULL, asking = NULL
           WHERE id = ? AND status = 'error' AND deleting = 0""",
        (search_id,),
    ).rowcount == 1


def request_delete_search(con: sqlite3.Connection, search_id: int) -> str | None:
    """검색 지우기를 줄 세운다. 도는 중(답을 기다리는 중 포함)이면 그 이유를 돌려준다."""
    with transaction(con):
        s = con.execute("SELECT status FROM searches WHERE id = ?", (search_id,)).fetchone()
        if s is None:
            return "없는 검색입니다."
        if s["status"] == "running":
            return "실행 중이거나 답을 기다리는 검색은 지울 수 없습니다. 끝난 뒤 지워 주세요."
        con.execute("DELETE FROM clips WHERE search_id = ? AND status = 'queued'", (search_id,))
        con.execute("UPDATE searches SET deleting = 1 WHERE id = ?", (search_id,))
    return None


def searches_to_delete(con: sqlite3.Connection) -> list[dict]:
    """영상을 자르는 중인 검색은 다 자른 뒤에 지운다(ffmpeg가 파일을 쓰고 있다)."""
    return [_search(r) for r in con.execute(
        """SELECT * FROM searches WHERE deleting = 1 AND NOT EXISTS (
               SELECT 1 FROM clips WHERE clips.search_id = searches.id AND clips.status = 'running') ORDER BY id"""
    )]


def forget_search(con: sqlite3.Connection, search_id: int) -> None:
    """파일을 지운 검색의 기록을 뺀다. 비용 장부(data/cost.sqlite)는 그대로 둔다."""
    with transaction(con):
        for table in ("clips", "search_photos", "questions"):
            con.execute(f"DELETE FROM {table} WHERE search_id = ?", (search_id,))
        con.execute("DELETE FROM searches WHERE id = ?", (search_id,))


# --- questions ---


def _question(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    for k in ("options", "defaults", "data", "answer"):
        d[k] = json.loads(d[k]) if d[k] is not None else None
    return d


def add_question(con: sqlite3.Connection, search_id: int, path: str, q: dict) -> None:
    """질문 파일 하나를 옮겨 온다. 이미 옮겼으면 아무것도 안 한다."""
    data = q.get("data") or {}
    con.execute(
        """INSERT OR IGNORE INTO questions (search_id, path, kind, text, options, multi, defaults, data, asked_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (search_id, path, data.get("kind"), q["text"], json.dumps(q["options"], ensure_ascii=False), int(bool(q["multi"])),
         json.dumps(q["default"]) if q.get("default") is not None else None, json.dumps(data, ensure_ascii=False), now()),
    )


def add_finder_question(con: sqlite3.Connection, search_id: int, key: str, q: dict) -> bool:
    """새 검색의 질문(interrupt)을 옮긴다. key가 같으면 이미 옮긴 것. 새로 넣었으면 True.
    q: {"kind": budget/gpu/question, "message", "options"(없으면 글로 답한다), "detail"}"""
    options = list(q.get("options") or []) or ["보내기"]
    data = {"kind": f"finder_{q.get('kind')}", "free_text": not q.get("options"), "detail": q.get("detail", "")}
    return con.execute(
        """INSERT OR IGNORE INTO questions (search_id, path, kind, text, options, multi, data, asked_at)
           VALUES (?, ?, ?, ?, ?, 0, ?, ?)""",
        (search_id, key, data["kind"], q.get("message", ""), json.dumps(options, ensure_ascii=False),
         json.dumps(data, ensure_ascii=False), now()),
    ).rowcount == 1


def question_paths(con: sqlite3.Connection, search_id: int) -> dict[str, dict]:
    return {r["path"]: _question(r) for r in con.execute("SELECT * FROM questions WHERE search_id = ?", (search_id,))}


def open_question(con: sqlite3.Connection, search_id: int) -> dict | None:
    """아직 답하지 않은 질문(검색은 한 번에 하나만 묻는다)."""
    return _question(con.execute(
        "SELECT * FROM questions WHERE search_id = ? AND answer IS NULL ORDER BY id DESC LIMIT 1", (search_id,)
    ).fetchone())


def answer_question(con: sqlite3.Connection, question_id: int, nums: list[int], by: str = "web",
                    text: str | None = None) -> str | None:
    """답을 적는다. 받을 수 없는 답이면 그 이유. text: 글로 답하는 질문(새 검색)의 답."""
    q = _question(con.execute("SELECT * FROM questions WHERE id = ?", (question_id,)).fetchone())
    if q is None:
        return "없는 질문입니다."
    if q["answer"] is not None:
        return "이미 답한 질문입니다."
    nums = list(dict.fromkeys(nums))
    if not nums or any(not 0 <= i < len(q["options"]) for i in nums) or (not q["multi"] and len(nums) > 1):
        return "하나 이상 골라 주세요." if not nums else "고를 수 없는 답입니다."
    if (q["data"] or {}).get("free_text") and not (text or "").strip():
        return "답을 적어 주세요."
    con.execute(
        """UPDATE questions SET answer = ?, answered_by = ?, answered_at = ?, written = ?, answer_text = ?
           WHERE id = ? AND answer IS NULL""",
        (json.dumps(nums), by, now(), int(by != "web"), (text or "").strip() or None, question_id),
    )
    return None


def unwritten_answers(con: sqlite3.Connection, search_id: int) -> list[dict]:
    """웹에서 답했지만 아직 답 파일을 쓰지 않은 질문."""
    return [_question(r) for r in con.execute(
        "SELECT * FROM questions WHERE search_id = ? AND answer IS NOT NULL AND written = 0", (search_id,)
    )]


def mark_written(con: sqlite3.Connection, question_id: int) -> None:
    con.execute("UPDATE questions SET written = 1 WHERE id = ?", (question_id,))


# --- search_photos ---


def upsert_photos(con: sqlite3.Connection, search_id: int, rows: list[dict]) -> None:
    con.executemany(
        """INSERT INTO search_photos (search_id, idx, seq, track_id, photo, p, reason, answers, label, dense, video, start_ms,
               end_ms, shown)
           VALUES (:search_id, :idx, :seq, :track_id, :photo, :p, :reason, :answers, :label, :dense, :video, :start_ms,
               :end_ms, :shown)
           ON CONFLICT (search_id, idx) DO UPDATE SET p = excluded.p, reason = excluded.reason,
               answers = excluded.answers, photo = excluded.photo, shown = MAX(shown, excluded.shown)""",
        [{"video": None, "start_ms": None, "end_ms": None, "shown": 0} | r
         | {"search_id": search_id, "answers": json.dumps(r.get("answers") or [], ensure_ascii=False)} for r in rows],
    )


def scene_index(con: sqlite3.Connection, search_id: int) -> dict[str, int]:
    """새 검색: 장면 번호(track_id 칸) → 사진 번호."""
    return {r["track_id"]: r["idx"] for r in con.execute(
        "SELECT track_id, idx FROM search_photos WHERE search_id = ?", (search_id,))}


def confirm_photo(con: sqlite3.Connection, search_id: int, idx: int) -> str | None:
    """사람이 "이 장면이 맞다"고 했다(새 검색). 못 하면 이유."""
    n = con.execute(
        """UPDATE search_photos SET confirmed = 1 WHERE search_id = ? AND idx = ?
           AND EXISTS (SELECT 1 FROM searches WHERE id = ? AND engine = 'finder')""",
        (search_id, idx, search_id),
    ).rowcount
    return None if n else "없는 사진입니다."


def confirmed_scenes(con: sqlite3.Connection, search_id: int) -> list[str]:
    return [r["track_id"] for r in con.execute(
        "SELECT track_id FROM search_photos WHERE search_id = ? AND confirmed = 1 ORDER BY idx", (search_id,))]


def photo_scores(con: sqlite3.Connection, search_id: int) -> dict[int, float | None]:
    """옮겨 온 사진 번호 → 점수(판단 실패를 다시 보내 점수가 생겼는지 보려고)."""
    return {r["idx"]: r["p"] for r in con.execute("SELECT idx, p FROM search_photos WHERE search_id = ?", (search_id,))}


def _photo(row: sqlite3.Row) -> dict:
    return dict(row) | {"answers": json.loads(row["answers"] or "[]")}


def list_photos(con: sqlite3.Connection, search_id: int, order: str = "score") -> list[dict]:
    by = "p IS NULL, p DESC, seq" if order == "score" else "seq DESC"
    return [_photo(r) for r in con.execute(f"SELECT * FROM search_photos WHERE search_id = ? ORDER BY {by}", (search_id,))]


def photos_by_idx(con: sqlite3.Connection, search_id: int, idx: list[int]) -> dict[int, dict]:
    if not idx:
        return {}
    rows = con.execute(
        f"SELECT * FROM search_photos WHERE search_id = ? AND idx IN ({','.join('?' * len(idx))})", [search_id, *idx]
    )
    return {r["idx"]: _photo(r) for r in rows}


def confirmed_photos(con: sqlite3.Connection, search_id: int) -> list[dict]:
    """사람이 확인한 장면의 사진: "찾았다"(후보) 또는 "이 중에 있다"(애매한 장면)로 답한 질문의 사진들. 점수순."""
    idx: list[int] = []
    for r in con.execute(
        "SELECT data FROM questions WHERE search_id = ? AND kind IN ('hits', 'maybe') AND answer = '[0]'", (search_id,)
    ):
        data = json.loads(r["data"] or "{}")
        idx += data.get("photos", []) + [i for g in data.get("scenes", []) for i in g]
    idx += [r["idx"] for r in con.execute(
        "SELECT idx FROM search_photos WHERE search_id = ? AND confirmed = 1", (search_id,))]  # 새 검색
    got = photos_by_idx(con, search_id, list(dict.fromkeys(idx)))
    return sorted(got.values(), key=lambda x: (x["p"] is None, -(x["p"] or 0), x["seq"]))


def best_per_track(con: sqlite3.Connection, search_id: int) -> list[dict]:
    """트랙마다 점수가 가장 높은 사진 하나(같으면 먼저 들어온 것). 점수순, 판단 실패만 있는 트랙은 끝."""
    best: dict[str, dict] = {}
    for ph in list_photos(con, search_id, "score"):
        best.setdefault(ph["track_id"], ph)  # 점수순으로 오므로 처음 것이 가장 높다
    return list(best.values())


# --- clips ---


def request_clip(con: sqlite3.Connection, search_id: int, idx: int, length_s: float = 20.0) -> dict | str:
    """장면 앞뒤 length_s/2초씩 자르기를 줄 세운다. 이미 있으면 그대로(오류였으면 다시 줄 세운다). 못 하면 이유."""
    ph = photos_by_idx(con, search_id, [idx]).get(idx)
    if ph is None:
        return "없는 사진입니다."
    v = get_video(con, ph["video"]) if ph["video"] else None
    if v is None or ph["start_ms"] is None:
        return "원본 영상을 찾을 수 없습니다."
    mid = (ph["start_ms"] + ph["end_ms"]) / 2000
    start = max(0.0, mid - length_s / 2)
    with transaction(con):
        con.execute(
            """INSERT INTO clips (search_id, idx, source, start_s, length_s, status, created_at)
               VALUES (?, ?, ?, ?, ?, 'queued', ?)
               ON CONFLICT (search_id, idx) DO UPDATE SET status = 'queued', error = NULL WHERE clips.status = 'error'""",
            (search_id, idx, v["source"], start, length_s, now()),
        )
    return get_clip(con, search_id, idx)


def get_clip(con: sqlite3.Connection, search_id: int, idx: int) -> dict | None:
    row = con.execute("SELECT * FROM clips WHERE search_id = ? AND idx = ?", (search_id, idx)).fetchone()
    return dict(row) if row else None


def claim_clip(con: sqlite3.Connection) -> dict | None:
    row = con.execute(
        """UPDATE clips SET status = 'running'
           WHERE id = (SELECT id FROM clips WHERE status = 'queued' ORDER BY id LIMIT 1) RETURNING *"""
    ).fetchone()
    return dict(row) if row else None


def update_clip(con: sqlite3.Connection, clip_id: int, **fields) -> None:
    cols = ", ".join(f"{k} = ?" for k in fields)
    con.execute(f"UPDATE clips SET {cols} WHERE id = ?", (*fields.values(), clip_id))


def requeue_running_clips(con: sqlite3.Connection) -> int:
    return con.execute("UPDATE clips SET status = 'queued' WHERE status = 'running'").rowcount


def has_pending(con: sqlite3.Connection) -> bool:
    """도는 중이거나 앞으로 돌 검색·전처리·구역 다시 만들기·영상 지우기·검색 지우기가 있으면 True(작업자가 재부팅을 막는 기준).
    앞 단계가 오류로 멈춘 영상의 queued 단계는 저절로 돌지 않으므로 세지 않는다."""
    return bool(
        con.execute("SELECT 1 FROM searches WHERE status IN ('queued', 'running') LIMIT 1").fetchone()
        or con.execute("SELECT 1 FROM zone_jobs WHERE status IN ('queued', 'running') LIMIT 1").fetchone()
        or con.execute("SELECT 1 FROM videos WHERE deleting = 1 LIMIT 1").fetchone()
        or con.execute("SELECT 1 FROM searches WHERE deleting = 1 LIMIT 1").fetchone()
        or con.execute("SELECT 1 FROM clips WHERE status IN ('queued', 'running') LIMIT 1").fetchone()
        or con.execute(
            """SELECT 1 FROM prep_jobs j WHERE j.status = 'running' OR (j.status = 'queued' AND NOT EXISTS (
                   SELECT 1 FROM prep_jobs p WHERE p.video_key = j.video_key AND p.seq < j.seq AND p.status = 'error'))
               LIMIT 1"""
        ).fetchone()
    )
