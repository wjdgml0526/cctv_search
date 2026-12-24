"""검색 하나의 API 비용을 한도 안에 묶는 장부.

- 보내기 전에 reserve(): 그 호출이 낼 수 있는 최대 금액(입력 전부를 캐시 쓰기 단가로, 출력은 최대 길이로)을
  잡아 두고, 쓴 돈 + 잡아 둔 돈 + 이번 최대 금액이 한도를 넘으면 OverBudget을 낸다(보내지 않는다).
- 답이 오면 settle(): 실제 사용량으로 금액을 고친다.
- 답을 못 받으면 fail(): 청구됐는지 모르므로 잡아 둔 금액을 쓴 것으로 친다.
  보내기 전에 거절된 것이 확실할 때만(charged=False) 0원으로 푼다.
- 프로세스가 죽어 pending으로 남은 호출은 이어 할 때 recover()가 잡아 둔 금액으로 확정한다.
  나중에 답을 찾아 settle()하면 실제 금액으로 다시 고친다.
- 마무리(후보 보여 주기, 요약)에 쓸 몫으로 한도에서 FINISH_KRW를 남겨 두고, final=True 호출만 쓴다.

금액은 원의 1/1000 단위 정수(mkrw)로, 호출마다 올림해 저장한다. 호출마다 그때의 단가와 환율도 남겨
가격표(config/prices.toml)를 고쳐도 지난 기록은 바뀌지 않는다. 서비스 가격을 정할 때 쓸 로그이기도 하다.
검색 번호 없이(search_id=None) 적은 호출은 구역 만들기 같은 준비 비용이고, 한도를 보지 않는다.
SDK의 자동 재시도는 끄고 다시 보낼 때마다 reserve()부터 해야 장부 밖 호출이 생기지 않는다(부르는 쪽의 일).
"""

import json
import math
import sqlite3
import threading
import tomllib
from datetime import datetime
from decimal import Decimal
from pathlib import Path

PRICES = Path("config/prices.toml")
FINISH_KRW = 50
# terra는 입력이 272K 토큰을 넘으면 요청 전체 단가가 오른다(입력 2배, 출력 1.5배). 가격표에 없는 구간이라 막는다
MAX_INPUT_TOKENS = 272_000

SCHEMA = """
CREATE TABLE IF NOT EXISTS budgets (
    search_id   TEXT PRIMARY KEY,
    limit_mkrw  INTEGER NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS budget_raises (
    id          INTEGER PRIMARY KEY,
    search_id   TEXT NOT NULL,
    add_mkrw    INTEGER NOT NULL,
    key         TEXT,               -- 같은 허락을 두 번 적지 않게(이어 하기)
    at          TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS budget_raises_key ON budget_raises (search_id, key);
CREATE TABLE IF NOT EXISTS calls (
    id                  INTEGER PRIMARY KEY,
    search_id           TEXT,               -- NULL이면 준비 비용(한도 없음)
    step                TEXT NOT NULL,      -- 예: plan, look, judge
    model               TEXT NOT NULL,
    status              TEXT NOT NULL,      -- pending / done / failed / lost / released
    final               INTEGER NOT NULL,   -- 마무리 몫을 쓸 수 있는 호출
    photos              INTEGER NOT NULL,
    est_input_tokens    INTEGER NOT NULL,
    max_output_tokens   INTEGER NOT NULL,
    reserved_mkrw       INTEGER NOT NULL,
    input_tokens        INTEGER,            -- 캐시 읽기·쓰기를 포함한 전체 입력
    cached_tokens       INTEGER,
    cache_write_tokens  INTEGER,
    output_tokens       INTEGER,            -- 추론 토큰 포함
    reasoning_tokens    INTEGER,
    cost_mkrw           INTEGER,            -- 확정 금액. pending이면 NULL
    unit_prices         TEXT NOT NULL,      -- 그때 쓴 단가(JSON, 달러/100만 토큰)
    krw_per_usd         TEXT NOT NULL,
    result              TEXT,
    error               TEXT,
    started_at          TEXT NOT NULL,
    ended_at            TEXT
);
CREATE INDEX IF NOT EXISTS calls_search ON calls (search_id);
CREATE TABLE IF NOT EXISTS gpu (
    id          INTEGER PRIMARY KEY,
    search_id   TEXT,
    step        TEXT NOT NULL,
    seconds     REAL NOT NULL,
    note        TEXT,
    at          TEXT NOT NULL
);
"""

PRICE_KEYS = {"입력": "input", "캐시_읽기": "cache_read", "캐시_쓰기": "cache_write", "출력": "output"}
CHARGED = ("done", "failed", "lost")  # cost_mkrw가 확정된 상태


class OverBudget(Exception):
    def __init__(self, search_id: str, need_krw: float, left_krw: float):
        self.search_id, self.need_krw, self.left_krw = search_id, need_krw, left_krw
        super().__init__(f"검색 {search_id}: 이번 호출 최대 {need_krw:.1f}원, 남은 한도 {left_krw:.1f}원")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_prices(path: Path = PRICES) -> dict:
    """{"krw_per_usd": Decimal, "models": {이름: {"input"|"cache_read"|"cache_write"|"output": Decimal}}}"""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"), parse_float=Decimal)
    models = {}
    for name, p in raw["모델"].items():
        missing = [k for k in PRICE_KEYS if k not in p]
        if missing:
            raise ValueError(f"{path}: {name}에 {', '.join(missing)} 단가가 없다")
        models[name] = {en: Decimal(p[ko]) for ko, en in PRICE_KEYS.items()}
    return {"krw_per_usd": Decimal(raw["환율"]["원_달러"]), "models": models}


def usage_of(u) -> dict:
    """OpenAI Responses API의 usage(객체 또는 dict)를 장부 항목으로."""
    if not isinstance(u, dict):
        u = u.model_dump()
    inp = u.get("input_tokens_details") or {}
    out = u.get("output_tokens_details") or {}
    return {
        "input_tokens": u.get("input_tokens") or 0,
        "cached_tokens": inp.get("cached_tokens") or 0,
        "cache_write_tokens": inp.get("cache_write_tokens") or 0,
        "output_tokens": u.get("output_tokens") or 0,
        "reasoning_tokens": out.get("reasoning_tokens") or 0,
    }


def _mkrw(usd_per_m: Decimal, krw_per_usd: Decimal) -> int:
    """100만 토큰당 달러 합(토큰 수 × 단가)을 원의 1/1000로 올림."""
    return math.ceil(usd_per_m / 1_000_000 * krw_per_usd * 1000)


def _krw(mkrw: int) -> float:
    return mkrw / 1000


class Ledger:
    def __init__(self, path: Path, prices: dict | None = None):
        self.prices = prices if prices is not None else load_prices()
        self.con = sqlite3.connect(path, isolation_level=None, check_same_thread=False, timeout=30)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(SCHEMA)
        self._lock = threading.Lock()  # 사진 판단은 여러 스레드가 한 장부를 같이 쓴다

    def close(self) -> None:
        self.con.close()

    def _tx(self, fn):
        """다른 프로세스와도 겹치지 않게 BEGIN IMMEDIATE 안에서 fn(con)을 한다."""
        with self._lock:
            self.con.execute("BEGIN IMMEDIATE")
            try:
                out = fn(self.con)
            except BaseException:
                self.con.execute("ROLLBACK")
                raise
            self.con.execute("COMMIT")
            return out

    def _unit(self, model: str) -> dict:
        try:
            return self.prices["models"][model]
        except KeyError:
            raise KeyError(f"가격표에 {model} 단가가 없다(config/prices.toml)") from None

    # --- 한도 ---

    def open_search(self, search_id: str, limit_krw: int = 1000) -> None:
        """처음이면 한도를 정한다. 이어 할 때 다시 불러도 한도는 그대로다."""
        self._tx(lambda c: c.execute(
            "INSERT OR IGNORE INTO budgets (search_id, limit_mkrw, created_at) VALUES (?, ?, ?)",
            (search_id, limit_krw * 1000, now()),
        ))

    def raise_limit(self, search_id: str, add_krw: int = 1000, key: str | None = None) -> bool:
        """사람이 더 찾기를 허락했을 때만 부른다. 같은 key로 다시 부르면 올리지 않고 False."""
        def run(c):
            if key is not None and c.execute("SELECT 1 FROM budget_raises WHERE search_id = ? AND key = ?",
                                             (search_id, key)).fetchone():
                return False
            if c.execute("UPDATE budgets SET limit_mkrw = limit_mkrw + ? WHERE search_id = ?",
                         (add_krw * 1000, search_id)).rowcount != 1:
                raise KeyError(f"한도가 없는 검색: {search_id}")
            c.execute("INSERT INTO budget_raises (search_id, add_mkrw, key, at) VALUES (?, ?, ?, ?)",
                      (search_id, add_krw * 1000, key, now()))
            return True
        return self._tx(run)

    @staticmethod
    def _used(c, search_id: str) -> int:
        """확정된 금액 + 답을 기다리는 호출의 잡아 둔 금액."""
        r = c.execute(
            f"""SELECT COALESCE(SUM(CASE WHEN status IN {CHARGED} THEN cost_mkrw
                                         WHEN status = 'pending' THEN reserved_mkrw ELSE 0 END), 0)
                FROM calls WHERE search_id = ?""",
            (search_id,),
        ).fetchone()
        return r[0]

    # --- 호출 ---

    def reserve(self, search_id: str | None, step: str, model: str, input_tokens: int, max_output_tokens: int,
                photos: int = 0, final: bool = False) -> int:
        """보내기 전에 최대 금액을 잡고 호출 번호를 돌려준다. 한도를 넘으면 OverBudget."""
        if input_tokens > MAX_INPUT_TOKENS:
            raise ValueError(f"입력 {input_tokens:,}토큰은 {MAX_INPUT_TOKENS:,}토큰을 넘어 단가가 바뀐다. 입력을 줄인다")
        p, rate = self._unit(model), self.prices["krw_per_usd"]
        need = _mkrw(input_tokens * p["cache_write"] + max_output_tokens * p["output"], rate)

        def run(c):
            if search_id is not None:
                b = c.execute("SELECT limit_mkrw FROM budgets WHERE search_id = ?", (search_id,)).fetchone()
                if b is None:
                    raise KeyError(f"한도를 정하지 않은 검색: {search_id}(open_search 먼저)")
                cap = b[0] - (0 if final else FINISH_KRW * 1000)
                left = cap - self._used(c, search_id)
                if need > left and need > 0:  # 0원 호출(로컬 판단)은 한도를 넘어도 막지 않는다
                    raise OverBudget(search_id, _krw(need), _krw(max(left, 0)))
            cur = c.execute(
                """INSERT INTO calls (search_id, step, model, status, final, photos, est_input_tokens,
                       max_output_tokens, reserved_mkrw, unit_prices, krw_per_usd, started_at)
                   VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?)""",
                (search_id, step, model, int(final), photos, input_tokens, max_output_tokens, need,
                 json.dumps({k: str(v) for k, v in p.items()}), str(rate), now()),
            )
            return cur.lastrowid
        return self._tx(run)

    def settle(self, call_id: int, usage, result: str | None = None) -> float:
        """실제 사용량으로 금액을 확정하고 원 단위 금액을 돌려준다. 잡아 둔 금액보다 커도 실제대로 적는다."""
        u = usage_of(usage)
        regular = u["input_tokens"] - u["cached_tokens"] - u["cache_write_tokens"]
        if regular < 0:
            raise ValueError(f"입력 토큰보다 캐시 토큰이 많다: {u}")

        def run(c):
            row = self._call(c, call_id)
            if row["status"] == "done":
                raise ValueError(f"이미 정산한 호출: {call_id}")
            p = {k: Decimal(v) for k, v in json.loads(row["unit_prices"]).items()}
            cost = _mkrw(regular * p["input"] + u["cached_tokens"] * p["cache_read"]
                         + u["cache_write_tokens"] * p["cache_write"] + u["output_tokens"] * p["output"],
                         Decimal(row["krw_per_usd"]))
            c.execute(
                """UPDATE calls SET status = 'done', input_tokens = ?, cached_tokens = ?, cache_write_tokens = ?,
                       output_tokens = ?, reasoning_tokens = ?, cost_mkrw = ?, result = ?, ended_at = ?
                   WHERE id = ?""",
                (u["input_tokens"], u["cached_tokens"], u["cache_write_tokens"], u["output_tokens"],
                 u["reasoning_tokens"], cost, result, now(), call_id),
            )
            return _krw(cost)
        return self._tx(run)

    def fail(self, call_id: int, error: str, charged: bool = True) -> None:
        """답을 못 받았다. 청구됐는지 모르면(기본) 잡아 둔 금액을 쓴 것으로, 확실히 거절됐으면 0원으로."""
        status, cost = ("failed", "reserved_mkrw") if charged else ("released", "0")

        def run(c):
            if self._call(c, call_id)["status"] != "pending":
                raise ValueError(f"답을 기다리는 호출이 아니다: {call_id}")
            c.execute(f"UPDATE calls SET status = ?, cost_mkrw = {cost}, error = ?, ended_at = ? WHERE id = ?",
                      (status, error, now(), call_id))
        self._tx(run)

    def recover(self, search_id: str) -> int:
        """이어 할 때 부른다. 끝을 못 본 호출을 잡아 둔 금액으로 확정하고 그 수를 돌려준다."""
        return self._tx(lambda c: c.execute(
            """UPDATE calls SET status = 'lost', cost_mkrw = reserved_mkrw, error = '이어 하기 전에 끝을 못 봄',
                   ended_at = ? WHERE search_id = ? AND status = 'pending'""",
            (now(), search_id),
        ).rowcount)

    def add_gpu(self, search_id: str | None, step: str, seconds: float, note: str = "") -> None:
        self._tx(lambda c: c.execute("INSERT INTO gpu (search_id, step, seconds, note, at) VALUES (?, ?, ?, ?, ?)",
                                     (search_id, step, seconds, note, now())))

    @staticmethod
    def _call(c, call_id: int) -> sqlite3.Row:
        row = c.execute("SELECT * FROM calls WHERE id = ?", (call_id,)).fetchone()
        if row is None:
            raise KeyError(f"없는 호출: {call_id}")
        return row

    # --- 보기 ---

    def summary(self, search_id: str) -> dict:
        """원 단위. left_krw는 마무리 몫을 빼지 않은 값."""
        with self._lock:
            c = self.con
            b = c.execute("SELECT limit_mkrw FROM budgets WHERE search_id = ?", (search_id,)).fetchone()
            if b is None:
                raise KeyError(f"한도를 정하지 않은 검색: {search_id}")
            used = self._used(c, search_id)
            r = c.execute(
                f"""SELECT COUNT(*) AS calls,
                           COALESCE(SUM(status = 'pending'), 0) AS pending,
                           COALESCE(SUM(CASE WHEN status IN {CHARGED} THEN cost_mkrw ELSE 0 END), 0) AS spent,
                           COALESCE(SUM(CASE WHEN status = 'done' THEN photos ELSE 0 END), 0) AS photos
                    FROM calls WHERE search_id = ?""",
                (search_id,),
            ).fetchone()
            gpu = c.execute("SELECT COALESCE(SUM(seconds), 0) FROM gpu WHERE search_id = ?", (search_id,)).fetchone()[0]
        return {
            "limit_krw": _krw(b[0]), "spent_krw": _krw(r["spent"]), "reserved_krw": _krw(used - r["spent"]),
            "left_krw": _krw(b[0] - used), "calls": r["calls"], "pending": r["pending"],
            "photos": r["photos"], "gpu_s": gpu,
        }
