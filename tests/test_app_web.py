import pytest
from fastapi.testclient import TestClient
from test_app_db import video

from app import db
from app.web.main import app
from app.web.routes.searches import group_videos


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "app.sqlite")
    with db.opened() as con:
        db.upsert_videos(con, [
            video("000000"), video("010000", start="2026-11-03T01:00:00"),
            video("G336clip", camera="G336", start="2018-03-07T11:10:06"),
        ])
    return TestClient(app)


def test_group_videos_by_camera_and_day():
    g = group_videos([video("y", camera="G1", start="2018-03-07T11:10:06") | {"duration_s": 300.2},
        video("010000", start="2026-11-03T01:00:00"), video("000000"), video("x", camera="G1", start=None),
    ])
    assert [c["camera"] for c in g] == ["CH02", "G1"]
    assert g[0]["days"][0]["day"] == "2026-11-03"
    assert [v["label"] for v in g[0]["days"][0]["videos"]] == ["01:00–02:00", "00:00–01:00"]
    assert g[1]["days"] == [
        {"day": "2018-03-07", "videos": [{"key": "y", "label": "11:10–11:15"}]},
        {"day": "날짜 모름", "videos": [{"key": "x", "label": "x"}]},
    ]


def test_home_goes_to_new_search(client):
    r = client.get("/", follow_redirects=False)
    assert r.headers["location"] == "/searches"


def test_new_search_lists_videos(client):
    r = client.get("/searches/new")
    assert r.status_code == 200
    for text in ("CH02", "G336", "2026-11-03", "00:00–01:00", 'value="000000"'):
        assert text in r.text


def test_create_search_queues_and_redirects(client):
    r = client.post("/searches", data={"prompt": " 물건을 내려놓는 사람 ", "videos": ["000000", "010000"],
                                       "max_photos": "300", "threshold": "0.6"}, follow_redirects=False)
    assert r.status_code == 303
    sid = int(r.headers["location"].rsplit("/", 1)[1])
    with db.opened() as con:
        s = db.get_search(con, sid)
    assert (s["prompt"], s["videos"], s["max_photos"], s["threshold"], s["status"]) == (
        "물건을 내려놓는 사람", ["000000", "010000"], 300, 0.6, "queued")

    page = client.get(f"/searches/{sid}")
    assert "대기 중" in page.text and 'hx-trigger="every 3s"' in page.text


@pytest.mark.parametrize("data, message", [
    ({"prompt": "", "videos": ["000000"]}, "찾을 장면"),
    ({"prompt": "x"}, "영상을 하나 이상"),
    ({"prompt": "x", "videos": ["000000"], "threshold": "1.5"}, "0~1"),
    ({"prompt": "x", "videos": ["000000"], "max_photos": "abc"}, "숫자"),
    ({"prompt": "x", "videos": ["999999"]}, "전처리가 끝난 영상이 아니다"),
])
def test_create_search_rejects_bad_input(client, data, message):
    r = client.post("/searches", data=data)
    assert r.status_code == 400
    assert message in r.text
    with db.opened() as con:
        assert con.execute("SELECT count(*) FROM searches").fetchone()[0] == 0


def test_bad_input_keeps_what_was_typed(client):
    r = client.post("/searches", data={"prompt": "고양이", "videos": ["010000"], "threshold": "2"})
    assert 'value="고양이"' in r.text
    assert 'value="010000" checked' in r.text


def test_status_stops_polling_when_finished(client):
    with db.opened() as con:
        sid = db.add_search(con, "x", ["000000"], 0, 0.5)
        db.update_search(con, sid, status="done", result="found")
    r = client.get(f"/searches/{sid}/live")
    assert "끝남" in r.text and "찾음" in r.text
    assert "hx-trigger" not in r.text


def test_unknown_search_is_404(client):
    assert client.get("/searches/999").status_code == 404


def test_error_hides_raw_result_and_folds_log(client):
    with db.opened() as con:
        sid = db.add_search(con, "x", ["000000"], 0, 0.5)
        db.update_search(con, sid, status="error", result="running", error="종료 코드 1\nTraceback")
    r = client.get(f"/searches/{sid}/live")
    assert "멈춤(오류)" in r.text and ">running<" not in r.text
    assert r.text.index("<details>") < r.text.index("종료 코드 1")  # 전체 오류는 접어 둔다


def test_new_search_hides_unready_videos(client):
    with db.opened() as con:
        db.upsert_videos(con, [video("prep", camera="CH09") | {"ready": 0}])
    r = client.get("/searches/new")
    assert "CH09" not in r.text and 'href="/videos"' in r.text


def test_videos_page_registers_and_polls(client):
    with db.opened() as con:
        db.set_sources(con, [{"path": "/v/new/clip.mp4", "key": "clip", "camera": "clip", "start_at": None,
                              "size_bytes": 2_000_000_000}])
    page = client.get("/videos")
    assert "clip.mp4" in page.text and "시작 시각 모름" in page.text and "2.0GB" in page.text
    assert 'hx-trigger' not in page.text  # 도는 전처리가 없으면 다시 읽지 않는다

    r = client.post("/videos/register", data={"paths": ["/v/new/clip.mp4"]}, follow_redirects=False)
    assert r.status_code == 303
    page = client.get("/videos")
    assert "모두 넣었습니다" in page.text
    assert page.text.count("기다림") == len(db.PREP_STAGES) and 'hx-trigger="every 3s"' in page.text


def test_videos_page_rejects_empty_pick(client):
    r = client.post("/videos/register", data={})
    assert r.status_code == 400 and "하나 이상" in r.text


def test_retry_requeues_error(client):
    with db.opened() as con:
        db.set_sources(con, [{"path": "/v/c.mp4", "key": "c", "camera": "c", "start_at": None, "size_bytes": 1}])
        db.register_videos(con, ["/v/c.mp4"])
        job = db.claim_prep_job(con)
        db.update_prep_job(con, job["id"], status="error", error="종료 코드 1\n망가짐")
    page = client.get("/videos")
    assert "다시 시도" in page.text and "망가짐" in page.text
    client.post("/videos/c/retry")
    with db.opened() as con:
        assert db.prep_jobs_by_video(con)["c"]["motion"]["status"] == "queued"


def test_delete_queues_and_shows_deleting(client):
    page = client.get("/videos")
    assert "/videos/000000/delete" in page.text and "원본은 서버 폴더에 남아" in page.text
    r = client.post("/videos/000000/delete", follow_redirects=False)
    assert r.status_code == 303
    page = client.get("/videos/table")
    assert "지우는 중" in page.text and 'hx-trigger="every 3s"' in page.text
    assert 'value="000000"' not in client.get("/searches/new").text


def test_delete_refused_while_searching(client):
    with db.opened() as con:
        db.add_search(con, "x", ["000000"], 0, 0.5)
    r = client.post("/videos/000000/delete")
    assert r.status_code == 400 and "도는 검색" in r.text


def test_delete_warns_uploaded_original(client):
    with db.opened() as con:
        db.upsert_videos(con, [video("up1") | {"source": str(db.UPLOAD_DIR / "up1.avi")}])
    assert "올린 원본 파일까지" in client.get("/videos").text


def test_search_list_order_states_and_resume(client):
    from datetime import datetime

    with db.opened() as con:
        a = db.add_search(con, "끝난 검색", ["000000"], 0, 0.5)
        b = db.add_search(con, "멈춘 검색", ["000000"], 300, 0.5)
        c = db.add_search(con, "질문 있는 검색", ["000000", "010000", "G336clip"], 300, 0.5)
        d = db.add_search(con, "도는 검색", ["000000"], 0, 0.5)
        db.update_search(con, a, status="done", result="not_found", judged=120, hits=2)
        db.update_search(con, b, status="error", error="종료 코드 1\nTraceback\nopenai.AuthenticationError: 키가 틀림")
        db.update_search(con, c, status="running", asking="outputs/ask/3/q.json", judged=30, started_at=datetime(2026, 12, 10, 9, 5).isoformat())
        db.update_search(con, d, status="running")
    page = client.get("/searches").text
    assert page.index("질문 있는 검색") < page.index("도는 검색") < page.index("멈춘 검색") < page.index("끝난 검색")
    assert "<title>(답 필요) 검색" in page and "답 필요" in page and "실행 중" in page
    assert "끝남 · 못 찾음" in page and "120 / 제한 없음" in page and "30 / 300" in page
    assert ">CH02 · 11-03 00:00–02:00<" in page and ">G336 · 03-07 11:10–12:10<" in page and "12-10 09:05" in page
    assert "openai.AuthenticationError: 키가 틀림" in page and "/searches/2/resume" in page
    assert 'hx-trigger="every 3s"' in page and "달러" not in page and "비용" not in page
    client.post(f"/searches/{b}/resume")
    with db.opened() as con:
        s = db.get_search(con, b)
    assert s["status"] == "queued" and s["error"] is None


def test_home_and_menu_go_to_search_list(client):
    assert client.get("/", follow_redirects=False).headers["location"] == "/searches"
    page = client.get("/searches")
    assert "아직 검색이 없습니다" in page.text and 'href="/searches/new"' in page.text
    assert "every 3s" not in page.text


def _search_with_photos(tmp_path, n=3):
    with db.opened() as con:
        sid = db.add_search(con, "고양이", ["000000"], 300, 0.5)
        db.update_search(con, sid, status="running", judged=n, hits=1, tier=2)
        rows = []
        for i in range(n):
            f = tmp_path / f"p{i}.jpg"
            f.write_bytes(b"jpg%d" % i)
            rows.append({"idx": i, "seq": i, "track_id": f"000000-00{i}-1", "photo": str(f), "p": [0.2, 0.9, None][i % 3],
                         "reason": f"이유 {i}", "answers": [], "label": f"00:00:0{i}–00:00:0{i}", "dense": 0})
        db.upsert_photos(con, sid, rows)
    return sid


def test_progress_page_shows_photos_in_both_orders(client, tmp_path):
    sid = _search_with_photos(tmp_path)
    page = client.get(f"/searches/{sid}").text
    assert "3 / 300장" in page and "2번째 묶음" in page and 'hx-trigger="every 3s"' in page
    assert page.index("이유 1") < page.index("이유 0") < page.index("판단 실패")  # 점수순, 실패는 끝
    recent = client.get(f"/searches/{sid}?order=recent").text
    assert recent.index("이유 2") < recent.index("이유 1") < recent.index("이유 0")
    assert client.get(f"/searches/{sid}/photos/1").content == b"jpg1"
    assert client.get(f"/searches/{sid}/photos/9").status_code == 404
    assert "새 검색</a>" not in page  # 위 메뉴는 검색·영상만


def test_hits_card_answers_once(client, tmp_path):
    sid = _search_with_photos(tmp_path)
    with db.opened() as con:
        db.add_question(con, sid, "outputs/ask/1/q.json", {
            "text": "후보 1장이 기준값 이상입니다. 결과를 보고 골라 주세요: outputs/rank/x.md",
            "options": ["찾았다", "없다(다음으로)"], "multi": False, "default": None,
            "data": {"kind": "hits", "photos": [1]}})
        qid = db.open_question(con, sid)["id"]
    page = client.get(f"/searches/{sid}").text
    assert "<title>(답 필요)" in page and "질문에 답해 주세요" in page and "outputs/rank" not in page
    card = page[page.index("qcard"):page.index("판단한 사진")]
    assert "이유 1" in card and "이유 0" not in card and 'value="1"' in card
    assert 'hx-trigger' not in page  # 고르는 동안 다시 읽지 않는다
    r = client.post(f"/searches/{sid}/questions/{qid}", data={"choice": "1"}, follow_redirects=False)
    assert r.status_code == 303
    with db.opened() as con:
        q = db.unwritten_answers(con, sid)[0]
    assert q["answer"] == [1] and q["answered_by"] == "web"
    r = client.post(f"/searches/{sid}/questions/{qid}", data={"choice": "0"})
    assert r.status_code == 400 and "이미 답한" in r.text


def test_zone_card_is_multi_choice(client, tmp_path):
    sid = _search_with_photos(tmp_path, 0)
    with db.opened() as con:
        db.add_question(con, sid, "outputs/ask/1/z.json", {
            "text": "[CH02] 어느 구역(또는 겹친 부분)을 볼까요? 요청: 고양이\n확인 이미지: cache/zones_terra/CH02_overlay.jpg",
            "options": ["통로", "수거장", "통로 ∩ 수거장"], "multi": True, "default": [1],
            "data": {"kind": "zone", "camera": "CH02"}})
        qid = db.open_question(con, sid)["id"]
    page = client.get(f"/searches/{sid}").text
    assert "/zones/CH02/overlay.jpg" in page and "확인 이미지" not in page
    assert 'name="choices" value="1" checked' in page and 'name="choices" value="0" >' in page
    assert client.post(f"/searches/{sid}/questions/{qid}", data={}).status_code == 400
    client.post(f"/searches/{sid}/questions/{qid}", data={"choices": ["0", "2"]})
    with db.opened() as con:
        assert db.unwritten_answers(con, sid)[0]["answer"] == [0, 2]


def test_result_page_csv_zip_and_clip(client, tmp_path):
    import io
    import zipfile

    sid = _search_with_photos(tmp_path)
    with db.opened() as con:
        db.update_search(con, sid, status="done", result="found", model="gpt-6.1-terra")
        con.execute("UPDATE search_photos SET video = '000000', start_ms = 30000, end_ms = 32000")
        db.add_question(con, sid, "q.json", {"text": "?", "options": ["찾았다", "없다"], "multi": False, "default": None,
                                             "data": {"kind": "hits", "photos": [1]}})
        db.answer_question(con, db.open_question(con, sid)["id"], [0])
    assert 'href="/searches/1/result"' in client.get("/searches").text  # 끝난 검색은 결과로
    assert "결과 보기" in client.get(f"/searches/{sid}").text
    page = client.get(f"/searches/{sid}/result").text
    sure = page[page.index("사람이 확인한 장면"):page.index("점수순 후보")]
    assert "이유 1" in sure and "이유 0" not in sure
    assert "/hdd/000000" in page and "gpt-6.1-terra" in page and "몇 초 다를 수" in page
    assert page.index("이유 1", page.index("점수순 후보")) < page.index("이유 0", page.index("점수순 후보"))
    csv_text = client.get(f"/searches/{sid}/result.csv").content.decode("utf-8-sig")
    lines = csv_text.splitlines()
    assert lines[0].startswith("순위,점수,시각") and lines[1].startswith("1,0.90,") and ",예," in lines[1]
    z = zipfile.ZipFile(io.BytesIO(client.get(f"/searches/{sid}/confirmed.zip").content))
    assert [zipfile.Path(z, n).read_bytes() for n in z.namelist()] == [b"jpg1"]

    r = client.post(f"/searches/{sid}/clips/1").text
    assert "자르는 중" in r and 'hx-trigger="every 1s"' in r
    with db.opened() as con:
        c = db.get_clip(con, sid, 1)
        assert c["start_s"] == 21.0
        out = tmp_path / "c.mp4"
        out.write_bytes(b"mp4")
        db.update_clip(con, c["id"], status="done", path=str(out))
    r = client.get(f"/searches/{sid}/clips/1").text
    assert "<video" in r and "hx-trigger" not in r
    assert client.get(f"/searches/{sid}/clips/1/video.mp4").content == b"mp4"
    assert "없는 사진입니다" in client.post(f"/searches/{sid}/clips/9").text


def test_delete_search_from_list(client, tmp_path):
    sid = _search_with_photos(tmp_path)
    page = client.get("/searches").text
    assert f"/searches/{sid}/delete" not in page and "disabled" in page  # 도는 동안은 못 누른다
    r = client.post(f"/searches/{sid}/delete")
    assert r.status_code == 400 and "끝난 뒤 지워 주세요" in r.text
    with db.opened() as con:
        db.update_search(con, sid, status="done")
    page = client.get("/searches").text
    assert f"/searches/{sid}/delete" in page and "원본 영상과 전처리 결과는 남습니다" in page
    r = client.post(f"/searches/{sid}/delete", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/searches"
    assert "고양이" not in client.get("/searches").text
    assert client.get(f"/searches/{sid}").status_code == 404
    assert client.post("/searches/999/delete").status_code == 404


def test_photo_info_for_viewer(client, tmp_path):
    sid = _search_with_photos(tmp_path)
    with db.opened() as con:
        con.execute("UPDATE search_photos SET video = '000000', answers = '[{\"name\": \"대상\", \"answer\": \"yes\"}]'")
    page = client.get(f"/searches/{sid}").text
    assert 'data-photos="judged"' in page and "viewer.js" in page and "_blank" not in page
    r = client.get(f"/searches/{sid}/photos/1/info").text
    for text in ("0.90", "이유 1", "00:00:01", "000000", "대상 yes", "영상 보기"):
        assert text in r
    assert "이 장면이 맞아요" not in r and "확인함" not in r  # 예전 검색은 질문 카드로 확인한다
    assert client.get(f"/searches/{sid}/photos/9/info").status_code == 404
    page = client.get(f"/searches/{sid}/result").text
    assert 'data-photos="confirmed"' in page and 'data-photos="tracks"' in page and "viewer.js" in page
