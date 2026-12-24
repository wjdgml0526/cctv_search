"""새 검색(finder)을 웹·작업자에 붙인 부분: DB, finder_job, check_finder, 웹 화면, 관리 비용 화면."""

import json
import sqlite3
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from test_app_db import video

from app import db
from app.web.main import app
from app.web.routes import admin
from app.worker import finder_job
from app.worker import main as worker

START = datetime(2026, 11, 3, 0, 0, 0)


def verdict(sid, answer="yes", start=60_000):
    return {"scene_id": sid, "video": "000000", "start_ms": start, "end_ms": start + 4000, "answer": answer,
            "reason": f"{sid} 이유", "question": "담배를 피우나?", "photos": [f"/tmp/{sid}.jpg"]}


def view(**kw):
    return {"status": "running", "mode": "", "steps": 3, "question": None, "verdicts": [], "shown": {},
            "confirmed": [], "result": None, "coverage": None} | kw


@pytest.fixture
def con(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "app.sqlite")
    monkeypatch.setattr(finder_job, "OUT_DIR", tmp_path / "finder")
    c = db.connect(tmp_path / "app.sqlite")
    db.upsert_videos(c, [video("000000"), video("010000", start="2026-11-03T01:00:00")])
    yield c
    c.close()


def finder_search(con, mode=None):
    sid = db.add_search(con, "담배 피우는 사람", ["000000"], 0, 0.75, engine="finder", mode=mode)
    s = db.claim_search(con)
    s |= finder_job.prepare(s)
    db.update_search(con, sid, finder_dir=s["finder_dir"], log_path=s["log_path"], model=s["model"])
    return sid, s


def write_view(s, v):
    (finder_job.folder(s) / "view.json").write_text(json.dumps(v, ensure_ascii=False))


# --- DB ---


def test_add_search_engine_and_mode(con):
    rank = db.add_search(con, "x", ["000000"], 0, 0.5)
    new = db.add_search(con, "y", ["000000"], 0, 0.75, engine="finder", mode="all")
    assert (db.get_search(con, rank)["engine"], db.get_search(con, rank)["mode"]) == ("rank", None)
    assert (db.get_search(con, new)["engine"], db.get_search(con, new)["mode"]) == ("finder", "all")
    with pytest.raises(ValueError):
        db.add_search(con, "z", ["000000"], 0, 0.5, engine="nope")


def test_set_mode_only_for_running_new_search(con):
    rank = db.add_search(con, "x", ["000000"], 0, 0.5)
    sid, _ = finder_search(con)
    assert db.set_mode(con, sid, "all") is None and db.get_search(con, sid)["mode"] == "all"
    assert db.set_mode(con, sid, "bad") == "없는 방식입니다."
    assert db.set_mode(con, rank, "one") == "끝났거나 새 검색이 아닙니다."
    db.update_search(con, sid, status="done")
    assert db.set_mode(con, sid, "one") is not None


def test_finder_question_free_text_answer(con):
    sid, _ = finder_search(con)
    assert db.add_finder_question(con, sid, "finder:1:0:a", {"kind": "question", "message": "어느 문?",
                                                             "options": None, "detail": "자세히"})
    assert not db.add_finder_question(con, sid, "finder:1:0:a", {"kind": "question", "message": "어느 문?"})
    q = db.open_question(con, sid)
    assert q["options"] == ["보내기"] and q["data"] == {"kind": "finder_question", "free_text": True,
                                                        "detail": "자세히"}
    assert db.answer_question(con, q["id"], [0], text="  ") == "답을 적어 주세요."
    assert db.answer_question(con, q["id"], [0], text=" 정문 ") is None
    [got] = db.unwritten_answers(con, sid)
    assert finder_job.reply_of(got) == {"answer": "정문"}


@pytest.mark.parametrize("kind, pick, reply", [
    ("budget", 0, {"more": True}), ("budget", 1, {"more": False}),
    ("gpu", 0, {"ok": True}), ("gpu", 1, {"ok": False}), ("question", 1, {"answer": "후문"}),
])
def test_reply_of(con, kind, pick, reply):
    sid, _ = finder_search(con)
    db.add_finder_question(con, sid, "k", {"kind": kind, "message": "?", "options": ["정문", "후문"]})
    q = db.open_question(con, sid)
    db.answer_question(con, q["id"], [pick])
    assert finder_job.reply_of(db.unwritten_answers(con, sid)[0]) == reply


# --- finder_job ---


def test_photo_rows_keep_numbers_and_mark_shown():
    v = view(verdicts=[verdict("a"), verdict("b", "no"), verdict("c", "unsure")], shown={"a": "메모"},
             confirmed=["c"])
    rows = finder_job.photo_rows(v, {"b": 4}, {"000000": START})
    assert [(r["track_id"], r["idx"], r["p"], r["shown"]) for r in rows] == [
        ("a", 5, 1.0, 1), ("b", 4, 0.0, 0), ("c", 6, 0.5, 1)]
    assert rows[0]["answers"] == [{"name": "판단", "answer": "예"}] and rows[0]["photo"] == "/tmp/a.jpg"
    assert rows[0]["label"].startswith("00:01:00") and "00:01:04" in rows[0]["label"]


def test_photo_rows_mark_no_samples_and_use_the_middle_frame():
    b = verdict("b", "no") | {"photos": ["/tmp/b0.jpg", "/tmp/b1.jpg", "/tmp/b2.jpg"]}
    v = view(verdicts=[b], shown={"b": "no 표본: 판단 모델이 no로 답한 장면"})
    [r] = finder_job.photo_rows(v, {}, {"000000": START})
    assert r["photo"] == "/tmp/b1.jpg" and r["shown"] == 1 and r["reason"] == "[no 표본] b 이유"


def test_prepare_writes_the_judge(con):
    _, s = finder_search(con)
    assert json.loads((finder_job.folder(s) / "job.json").read_text())["judge"] == finder_job.JUDGE


def test_sync_moves_photos_mode_question_and_writes_inbox(con):
    sid, s = finder_search(con)
    write_view(s, view(mode="one", verdicts=[verdict("a"), verdict("b", "no")],
                       question={"kind": "budget", "message": "장면 2개 확인. 더 찾아볼까요?",
                                 "options": ["더 찾기", "그만"]},
                       coverage={"scope": None, "missing": ["범위"]}))
    finder_job.sync(con, s, {"000000": START})
    got = db.get_search(con, sid)
    assert (got["judged"], got["hits"], got["mode"], got["asking"]) == (2, 1, "one", "finder")
    assert got["coverage"] == {"scope": None, "missing": ["범위"]}
    q = db.open_question(con, sid)
    assert q["kind"] == "finder_budget" and q["text"] == "장면 2개 확인. 더 찾아볼까요?"
    finder_job.sync(con, s, {"000000": START})  # 같은 질문은 두 번 넣지 않는다
    assert len(db.question_paths(con, sid)) == 1

    idx = db.scene_index(con, sid)
    assert db.confirm_photo(con, sid, idx["a"]) is None
    db.set_mode(con, sid, "all")
    s["mode"] = "all"
    finder_job.sync(con, s, {"000000": START})
    assert json.loads((finder_job.folder(s) / "inbox.json").read_text()) == {"mode": "all", "confirmed": ["a"]}
    assert db.get_search(con, sid)["mode"] == "all"  # view의 mode가 사람이 바꾼 것을 덮지 않는다


@pytest.mark.parametrize("v, rc, expect", [
    (view(status="done", result={"status": "candidates", "summary": "찾음"}), 0, ("done", "found")),
    (view(status="done", result={"status": "not_found", "summary": ""}), 0, ("done", "not_found")),
    (view(status="stopped", result={"status": "stopped"}), 0, ("done", "stopped")),
    (view(status="done", result={"status": "answered", "summary": "답"}), 0, ("done", "answered")),
    (view(status="running"), 0, ("error", None)),
    (None, 1, ("error", None)),
])
def test_outcome(tmp_path, v, rc, expect):
    out = finder_job.outcome(v, rc, str(tmp_path / "run.log"))
    assert (out["status"], out.get("result")) == expect


# --- 작업자 ---


class P:
    def __init__(self, rc=None):
        self.rc = rc

    def poll(self):
        return self.rc


def test_check_finder_waits_for_answer_then_resumes_then_finishes(con, monkeypatch):
    sid, s = finder_search(con)
    started = []
    monkeypatch.setattr(finder_job, "start", lambda s, reply=None: started.append(reply) or P())
    proc = P()
    procs = {sid: (s, proc)}
    q = {"kind": "question", "message": "어느 문?", "options": ["정문", "후문"]}
    write_view(s, view(status="waiting", question=q, verdicts=[verdict("a")]))
    worker.check_searches(con, procs)
    assert db.get_search(con, sid)["asking"] == "finder" and procs[sid][1] is proc  # 아직 도는 중

    proc.rc = 0
    worker.check_searches(con, procs)
    assert procs[sid][1] is None and db.get_search(con, sid)["status"] == "running"  # 답을 기다린다
    worker.check_searches(con, procs)
    assert not started

    db.answer_question(con, db.open_question(con, sid)["id"], [1])
    worker.check_searches(con, procs)
    assert started == [{"answer": "후문"}] and procs[sid][1] is not None
    assert db.get_search(con, sid)["asking"] is None and not db.unwritten_answers(con, sid)

    write_view(s, view(status="done", verdicts=[verdict("a")], result={"status": "candidates", "summary": "a예요"}))
    procs[sid][1].rc = 0
    worker.check_searches(con, procs)
    got = db.get_search(con, sid)
    assert (got["status"], got["result"], got["summary"]) == ("done", "found", "a예요") and not procs


def test_launch_finder_does_not_start_while_waiting(con, monkeypatch):
    _, s = finder_search(con)
    monkeypatch.setattr(finder_job, "start", lambda s, reply=None: P())
    write_view(s, view(status="waiting", question={"kind": "question", "message": "?", "options": ["예"]}))
    assert worker.launch_finder(con, s) is None
    write_view(s, view())
    assert worker.launch_finder(con, s) is not None


# --- 웹 ---


@pytest.fixture
def client(con):
    return TestClient(app)


def test_create_new_search_with_mode(client, con):
    r = client.post("/searches", data={"prompt": "담배", "videos": ["000000"], "engine": "finder", "mode": "all"},
                    follow_redirects=False)
    sid = int(r.headers["location"].rsplit("/", 1)[1])
    s = db.get_search(con, sid)
    assert (s["engine"], s["mode"], s["max_photos"]) == ("finder", "all", 0)
    assert client.post("/searches", data={"prompt": "x", "videos": ["000000"], "engine": "finder",
                                          "mode": "bad"}).status_code == 400
    page = client.get("/searches/new").text
    assert 'name="engine" value="finder"' in page and 'name="mode" value="all"' in page


def test_live_page_shows_answers_mode_and_coverage_without_money(client, con):
    sid, s = finder_search(con, mode="all")
    cov = {"scope": {"videos": ["000000"], "scan": "pose"}, "videos": {"000000": {
        "range_s": 3600, "scanned_s": 1800, "caught": 5, "caught_s": 20, "judged": 4, "shown": 1}},
        "unjudged": 1, "gaps": {"samples": 20, "hits": 0, "need": 20, "upper_95": 0.139},
        "missing": ["000000: 훑지 않은 구간 1800초(pose)"]}
    write_view(s, view(mode="all", verdicts=[verdict("a"), verdict("b", "no")], shown={"a": ""}, coverage=cov))
    finder_job.sync(con, s, {"000000": START})
    db.update_search(con, sid, summary="문 앞에서 a를 봤다")
    page = client.get(f"/searches/{sid}").text
    for text in ("판단한 장면 2개 · 예 1개", "끝까지 확인", "하나 찾기로 바꾸기", "보여 준 후보", "이 장면이 맞아요",
                 "훑은 시간 1800 / 3600초", "13.9%", "아직 못 본 것 1가지", "문 앞에서 a를 봤다", ">아니오"):
        assert text in page, text
    assert "원" not in page.replace("원본", "")  # 금액은 관리 화면에서만


def test_mode_switch_and_confirm_routes(client, con):
    sid, s = finder_search(con)
    write_view(s, view(verdicts=[verdict("a")]))
    finder_job.sync(con, s, {"000000": START})
    r = client.post(f"/searches/{sid}/mode", data={"mode": "one"}, follow_redirects=False)
    assert r.status_code == 303 and db.get_search(con, sid)["mode"] == "one"
    assert client.post(f"/searches/{sid}/mode", data={"mode": "x"}).status_code == 400
    idx = db.scene_index(con, sid)["a"]
    r = client.post(f"/searches/{sid}/photos/{idx}/confirm", follow_redirects=False)
    assert r.status_code == 303 and db.confirmed_scenes(con, sid) == ["a"]
    info = client.get(f"/searches/{sid}/photos/{idx}/info").text  # 크게 보기 창
    assert "확인함" in info and "이 장면이 맞아요" not in info
    assert client.post(f"/searches/{sid}/photos/99/confirm").status_code == 400
    assert "확인함" in client.get(f"/searches/{sid}").text


def test_free_text_question_card_and_answer(client, con):
    sid, _ = finder_search(con)
    db.add_finder_question(con, sid, "k", {"kind": "question", "message": "어느 문인가요?", "options": None,
                                           "detail": "문이 둘"})
    db.update_search(con, sid, asking="finder")
    page = client.get(f"/searches/{sid}").text
    assert "어느 문인가요?" in page and '<textarea name="text"' in page and "문이 둘" in page
    q = db.open_question(con, sid)
    assert client.post(f"/searches/{sid}/questions/{q['id']}", data={"choice": "0", "text": ""}).status_code == 400
    r = client.post(f"/searches/{sid}/questions/{q['id']}", data={"choice": "0", "text": "정문"},
                    follow_redirects=False)
    assert r.status_code == 303 and db.unwritten_answers(con, sid)[0]["answer_text"] == "정문"


def test_result_page_for_not_found(client, con):
    sid, s = finder_search(con, mode="all")
    write_view(s, view(verdicts=[verdict("a", "no")]))
    finder_job.sync(con, s, {"000000": START})
    db.update_search(con, sid, status="done", result="not_found", summary="범위를 다 봤다")
    page = client.get(f"/searches/{sid}/result").text
    for text in ("끝남 · 못 찾음", "이 범위에서 이 방법으로는 찾지 못했습니다.", "범위를 다 봤다", "판단한 장면",
                 "아니오", "끝까지 확인"):
        assert text in page, text
    assert "새 검색" in client.get("/searches").text


# --- 관리 비용 화면 ---


def test_admin_costs_reads_ledger(client, con, tmp_path, monkeypatch):
    path = tmp_path / "cost.sqlite"
    monkeypatch.setenv("CCTV_COST_DB", str(path))
    assert "아직 적힌 비용이 없습니다" in client.get("/admin/costs").text
    from cctv.finder.cost import SCHEMA

    c = sqlite3.connect(path)
    c.executescript(SCHEMA)
    c.execute("INSERT INTO budgets VALUES ('web-1', 1000000, 'now')")
    c.execute("INSERT INTO budget_raises (search_id, add_mkrw, key, at) VALUES ('web-1', 1000000, 'ask1', 'now')")
    cols = ("search_id, step, model, status, final, photos, est_input_tokens, max_output_tokens, reserved_mkrw, "
            "cost_mkrw, unit_prices, krw_per_usd, started_at")
    for sid, status, cost in (("web-1", "done", 12345), ("web-1", "failed", 1000), (None, "done", 500)):
        c.execute(f"INSERT INTO calls ({cols}) VALUES (?, 'plan', 'm', ?, 0, 2, 1, 1, 1, ?, '{{}}', '1322', 'now')",
                  (sid, status, cost))
    c.execute("INSERT INTO gpu (search_id, step, seconds, at) VALUES ('web-1', 'pose', 33.4, 'now')")
    c.commit()
    c.close()
    page = client.get("/admin/costs").text
    assert "web-1" in page and "2,000.0" in page and "13.3" in page and "33" in page and "준비 비용" in page
    assert "지운 검색" in page and 'href="/searches/1"' not in page  # 장부에는 있지만 기록을 지운 검색
    rows, prep = admin.cost_rows(path)
    assert (rows[0]["calls"], rows[0]["failed"], rows[0]["photos"]) == (2, 1, 2) and prep["spent"] == 500
