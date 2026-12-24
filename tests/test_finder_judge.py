import threading
from decimal import Decimal

import pytest

from cctv.finder.cost import Ledger
from cctv.finder.judge import Answers, Judge, _clean
from cctv.finder.photos import Photo, Scene, Shot

M = "gpt-6.1-terra"
PRICES = {"krw_per_usd": Decimal(1000), "models": {M: {
    "input": Decimal(1), "cache_read": Decimal("0.05"), "cache_write": Decimal("1.25"), "output": Decimal(5)}}}
VIDEO = "2018-03-07.11-10-01.11-15-01.bus.G506"


def usage(inp=1000, out=100):
    return {"input_tokens": inp, "output_tokens": out, "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0}}


def item(i: int):
    sc = Scene(VIDEO, i * 10_000, i * 10_000 + 2000)
    p = Photo(f"/x/{VIDEO}/p{i}.jpg", VIDEO, sc.id, (Shot(sc.start_ms, None),), (480, 284), (1, 1))
    return sc, [p]


class FakeModel:
    def __init__(self, answer="yes", fail_on=()):
        self.calls, self.answer, self.fail_on = [], answer, set(fail_on)
        self.lock = threading.Lock()

    def __call__(self, question, photos):
        with self.lock:
            self.calls.append(photos[0].path)
        if any(f"p{i}." in photos[0].path for i in self.fail_on):
            raise RuntimeError("timeout")
        return {"answer": self.answer, "reason": "보인다", "at_ms": photos[0].shots[0].ms}, usage()


@pytest.fixture
def parts(tmp_path):
    led = Ledger(tmp_path / "cost.sqlite", PRICES)
    led.open_search("s1", 1000)
    ans = Answers(tmp_path / "answers.sqlite")
    yield led, ans
    led.close()
    ans.close()


def test_judges_in_order_and_reuses_answers(parts, tmp_path):
    led, ans = parts
    fake = FakeModel()
    j = Judge("s1", fake, led, ans, workers=3)
    items = [item(i) for i in range(6)]
    r = j.run(items, "사람이 상자를 드나?")
    assert [v.scene_id for v in r.verdicts] == [sc.id for sc, _ in items]
    assert all(v.answer == "yes" and not v.cached for v in r.verdicts) and r.verdicts[2].at_ms == 20_000
    assert len(fake.calls) == 6 and led.summary("s1")["calls"] == 6 and led.summary("s1")["photos"] == 6
    # 같은 질문은 다시 보내지 않는다(이어 하기). 새 저장소 객체로 열어도 같다
    ans2 = Answers(tmp_path / "answers.sqlite")
    r2 = Judge("s1", fake, led, ans2).run(items, "사람이 상자를 드나?")
    assert all(v.cached for v in r2.verdicts) and len(fake.calls) == 6
    ans2.close()
    # 질문이 다르면 새로 본다
    Judge("s1", fake, led, ans).run(items[:1], "다른 질문")
    assert len(fake.calls) == 7


def test_budget_stops_sending_and_reports_skipped(tmp_path):
    led = Ledger(tmp_path / "cost.sqlite", PRICES)
    led.open_search("s1", 61)  # 남김 50원 → 11원. 판단 하나 예약 약 9원, 실제 1.5원 → 두 개까지
    r = Judge("s1", FakeModel(), led, Answers(tmp_path / "a.sqlite"), workers=1).run([item(i) for i in range(4)], "q")
    assert r.budget_hit and len(r.verdicts) == 2 and len(r.skipped) == 2
    assert led.summary("s1")["pending"] == 0


def test_errors_do_not_stop_the_rest(parts):
    led, ans = parts
    r = Judge("s1", FakeModel(fail_on=[1]), led, ans, workers=2, refused=lambda e: False).run(
        [item(i) for i in range(3)], "q")
    assert [v.answer for v in r.verdicts] == ["yes", "error", "yes"] and "timeout" in r.verdicts[1].reason
    s = led.summary("s1")
    assert s["pending"] == 0 and s["calls"] == 3  # 실패한 호출은 잡아 둔 금액으로 남는다


def test_bad_answer_format_is_an_error(parts):
    led, ans = parts
    r = Judge("s1", FakeModel(answer="maybe"), led, ans).run([item(0)], "q")
    assert r.verdicts[0].answer == "error"
    assert _clean({"answer": "YES", "reason": "r", "at_ms": None}) == {"answer": "yes", "reason": "r", "at_ms": None}


L = "qwen3.6-35b-a3b-iq4xs"
FREE = {"input": Decimal(0), "cache_read": Decimal(0), "cache_write": Decimal(0), "output": Decimal(0)}


class FakeLocal(FakeModel):
    local = True
    model = L
    max_tokens = 256

    def __init__(self, **kw):
        super().__init__(**kw)
        self.sessions = 0
        self.inside = False

    def session(self):
        from contextlib import contextmanager

        @contextmanager
        def cm():
            self.sessions += 1
            self.inside = True
            try:
                yield
            finally:
                self.inside = False
        return cm()

    def __call__(self, question, photos):
        assert self.inside  # 서버를 띄운 동안에만 부른다
        return super().__call__(question, photos)


def test_local_judge_opens_one_session_and_is_free(tmp_path):
    led = Ledger(tmp_path / "cost.sqlite", {**PRICES, "models": {**PRICES["models"], L: FREE}})
    led.open_search("s1", 50)  # 마무리 몫(50원)만 남아도 0원 판단은 막지 않는다
    ans = Answers(tmp_path / "a.sqlite")
    fake = FakeLocal(fail_on=[2])
    j = Judge("s1", fake, led, ans)
    assert j.model == L and j.workers == 1 and j.max_output == 256 and j.local
    r = j.run([item(i) for i in range(3)], "q")
    assert [v.answer for v in r.verdicts] == ["yes", "yes", "error"] and not r.budget_hit
    assert fake.sessions == 1
    s = led.summary("s1")
    assert s["spent_krw"] == 0 and s["calls"] == 3 and s["gpu_s"] > 0  # 실패도 청구 없음, GPU 시간은 적는다
    # 다 저장된 답이면 서버를 띄우지 않는다
    j.run([item(i) for i in range(2)], "q")
    assert fake.sessions == 1
    ans.close()
    led.close()


def test_llama_judge_talks_to_the_server(tmp_path):
    import json
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from cctv.finder.judge import JSON_NOTE, SYSTEM, LlamaJudge, parse_json
    from cctv.finder.judge_server import ExternalServer

    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = {"choices": [{"message": {"content": '답: {"answer": "no", "reason": "안 보인다", "at_ms": null}'}}],
                   "usage": {"prompt_tokens": 900, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 5}}}
            b = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        pics = []
        for i in range(2):
            f = tmp_path / f"{i}.jpg"
            f.write_bytes(b"\xff\xd8jpeg")
            pics.append(Photo(str(f), VIDEO, "x", (Shot(1000.0 * i, (0, 0, 5, 5)),), (320, 320), (1, 1), single=True))
        lj = LlamaJudge(ExternalServer(f"http://127.0.0.1:{srv.server_port}/"))
        ans, u = lj("물건을 내려놓나?", pics)
    finally:
        srv.shutdown()
    assert ans == {"answer": "no", "reason": "안 보인다", "at_ms": None}
    assert u == {"input_tokens": 900, "output_tokens": 20, "input_tokens_details": {"cached_tokens": 5}}
    msgs = seen["body"]["messages"]
    assert msgs[0]["content"] == SYSTEM + JSON_NOTE
    parts = msgs[1]["content"]
    assert [p["type"] for p in parts] == ["image_url", "image_url", "text"]
    assert "[0, 1000]" in parts[-1]["text"] and seen["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert parse_json("없음") == {}
