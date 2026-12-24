import json
from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from cctv.finder.cost import Ledger
from cctv.finder.judge import Answers, Judge
from cctv.finder.loop import Loop, run, scenes_of, usage_from
from tests.test_finder_tools import VIDEO, ws  # noqa: F401  (픽스처)

M = "gpt-6.1-terra"
PRICES = {"krw_per_usd": Decimal(1000), "models": {M: {
    "input": Decimal(1), "cache_read": Decimal("0.05"), "cache_write": Decimal("1.25"), "output": Decimal(5)}}}


class Crash(BaseException):
    """프로세스가 죽은 것처럼: 루프가 잡지 않는다."""


def ai(*calls, text="", inp=1000, out=200, cached=0):
    tcs = [{"name": n, "args": a, "id": f"c{i}-{n}", "type": "tool_call"} for i, (n, a) in enumerate(calls)]
    return AIMessage(text, tool_calls=tcs, usage_metadata={
        "input_tokens": inp, "output_tokens": out, "total_tokens": inp + out,
        "input_token_details": {"cache_read": cached}, "output_token_details": {"reasoning": 50}})


class FakeChat:
    def __init__(self, script):
        self.script, self.seen = list(script), []

    def invoke(self, msgs):
        self.seen.append(list(msgs))
        nxt = self.script.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


@pytest.fixture
def led(tmp_path):
    lg = Ledger(tmp_path / "cost.sqlite", PRICES)
    yield lg
    lg.close()


def make(chat, led, ws, tmp_path, **kw):  # noqa: F811
    return Loop("s1", chat, led, ws, out_dir=tmp_path / "runs", **kw)


def test_usage_from_maps_langchain_fields():
    u = usage_from(ai(inp=900, out=100, cached=600))
    assert u == {"input_tokens": 900, "output_tokens": 100,
                 "input_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 0},
                 "output_tokens_details": {"reasoning_tokens": 50}}


def test_full_search_overview_look_rank_finish(tmp_path, led, ws):  # noqa: F811
    chat = FakeChat([
        ai(("overview", {}), text="하나 찾기로 본다"),
        ai(("look", {"video": VIDEO, "at_ms": [1000, 3000], "mode": "frame", "box": None}),
           ("rank", {"phrase": "a person", "kind": "track", "order": None, "videos": None, "name": "people"})),
        None,  # 아래에서 채운다(장면 번호가 필요)
    ])
    loop = make(chat, led, ws, tmp_path)
    # 세 번째 답은 rank 결과의 첫 장면을 고른다
    scenes, _ = ws.rank("a person", "track", None, None)
    first = scenes[0].id
    chat.script[-1] = ai(("finish", {"status": "candidates", "summary": "t1 후보", "scene_ids": [first, "zzz"]}))
    v = run(loop, "사람 찾기", limit_krw=1000)
    assert v["status"] == "done" and v["steps"] == 3
    r = v["result"]
    assert r["status"] == "candidates" and r["scene_ids"] == [first] and r["unknown_ids"] == ["zzz"]
    assert r["scenes"][0]["track"] == "t1"
    assert [s.id for s in scenes_of(v, "people")] == [s.id for s in scenes]
    # 두 번째 호출에는 overview 결과가, 세 번째 호출에는 사진이 들어갔다
    second, third = chat.seen[1], chat.seen[2]
    tool_msgs = [m for m in second if isinstance(m, ToolMessage)]
    assert tool_msgs[0].name == "overview" and "[비용]" not in tool_msgs[0].content  # 금액은 계획 LLM에게도 안 보낸다
    img = [m for m in third if isinstance(m, HumanMessage) and isinstance(m.content, list)]
    assert len(img) == 1 and img[0].content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    rank_msg = next(m for m in third if isinstance(m, ToolMessage) and m.name == "rank")
    assert json.loads(rank_msg.content.split("\n")[0])["set"] == "people"
    s = led.summary("s1")
    assert s["calls"] == 3 and s["pending"] == 0 and s["spent_krw"] > 0
    kinds = [json.loads(x)["kind"] for x in (tmp_path / "runs" / "s1" / "trace.jsonl").read_text().splitlines()]
    assert kinds.count("plan") == 3 and kinds.count("tool") == 4
    # 끝난 검색을 다시 부르면 아무것도 부르지 않는다
    assert run(loop, "사람 찾기")["status"] == "done" and len(chat.seen) == 3


def test_tool_error_goes_back_to_the_planner(tmp_path, led, ws):  # noqa: F811
    chat = FakeChat([ai(("look", {"video": "nope", "at_ms": [0], "mode": "frame", "box": None})),
                     ai(text="못 찾았다")])
    v = run(make(chat, led, ws, tmp_path), "x")
    err = next(m for m in chat.seen[1] if isinstance(m, ToolMessage))
    assert "범위에 없는 영상" in err.content
    assert v["status"] == "answered" and v["result"]["summary"] == "못 찾았다"


def test_resume_after_crash_does_not_redo_finished_steps(tmp_path, led, ws):  # noqa: F811
    chat = FakeChat([ai(("overview", {})), Crash()])
    loop = make(chat, led, ws, tmp_path)
    with pytest.raises(Crash):
        run(loop, "x")
    assert led.summary("s1")["pending"] == 1  # 답을 못 받은 호출
    chat.script = [ai(text="못 찾았다")]
    v = run(loop, "x")
    assert v["status"] == "answered"
    assert len(chat.seen) == 3  # overview 호출은 다시 하지 않았다
    assert any(isinstance(m, ToolMessage) and m.name == "overview" for m in chat.seen[2])
    s = led.summary("s1")
    assert s["pending"] == 0 and s["calls"] == 3  # 잃은 호출은 잡아 둔 금액으로 남는다
    assert "recover" in (tmp_path / "runs" / "s1" / "trace.jsonl").read_text()


def test_api_error_is_recorded_and_raised(tmp_path, led, ws):  # noqa: F811
    chat = FakeChat([ValueError("boom")])
    loop = make(chat, led, ws, tmp_path, refused=lambda e: True)
    with pytest.raises(ValueError):
        run(loop, "x")
    s = led.summary("s1")
    assert s["pending"] == 0 and s["spent_krw"] == 0  # 청구 전 거절: 예약을 푼다


def _over_budget_first(chat_rest):
    # 한도 90원(남김 50원 → 쓸 수 있는 40원). 첫 호출 예약 약 31원, 실제 26원 → 두 번째 예약(약 22원)이 넘친다
    return FakeChat([ai(("overview", {}), inp=1000, out=5000), *chat_rest])


def test_budget_asks_without_money_and_raises_once(tmp_path, led, ws):  # noqa: F811
    chat = _over_budget_first([ai(text="없다")])
    loop = make(chat, led, ws, tmp_path)
    v = run(loop, "x", limit_krw=90)
    q = v["question"]
    assert q["kind"] == "budget" and q["message"] == "장면 0개 확인. 더 찾아볼까요?" and "원" not in q["message"]
    assert len(chat.seen) == 1 and not v.get("status")
    with pytest.raises(ValueError, match="reply"):
        run(loop, "x")
    v = run(loop, "x", reply={"more": True})
    assert v["status"] == "answered" and len(chat.seen) == 2
    assert "한도가 1000원 늘었다" in chat.seen[1][-1].content
    assert led.summary("s1")["limit_krw"] == 1090
    assert led.con.execute("SELECT COUNT(*) FROM budget_raises").fetchone()[0] == 1


def test_budget_stop_lets_the_planner_finish_from_the_reserve(tmp_path, led, ws):  # noqa: F811
    chat = _over_budget_first([ai(("finish", {"status": "stopped", "summary": "그만", "scene_ids": []}))])
    loop = make(chat, led, ws, tmp_path)
    run(loop, "x", limit_krw=90)
    v = run(loop, "x", reply={"more": False, "mode": "all"})
    assert v["status"] == "done" and v["result"]["status"] == "stopped" and v["mode"] == "all"
    last = chat.seen[1][-1].content
    assert "그만하기로" in last and "끝까지 확인" in last
    assert led.summary("s1")["limit_krw"] == 90  # 올리지 않았다


def test_stop_without_reserve_left_ends_with_what_was_found(tmp_path, led, ws):  # noqa: F811
    chat = FakeChat([ai(("overview", {}), inp=1000, out=14000)])  # 실제 71원: 마무리 몫까지 거의 썼다
    loop = make(chat, led, ws, tmp_path)
    v = run(loop, "x", limit_krw=90)
    assert v["question"]["kind"] == "budget"
    v = run(loop, "x", reply={"more": False})
    assert v["status"] == "stopped" and v["result"]["scene_ids"] == [] and len(chat.seen) == 1


def judge_of(tmp_path, led, answer=lambda photos: "yes", crash_on=None, out=50):
    calls = []

    def fn(question, photos):
        calls.append(photos[0].scene)
        if crash_on is not None and len(calls) == crash_on:
            raise Crash()
        return {"answer": answer(photos), "reason": "상자를 들었다", "at_ms": None}, {
            "input_tokens": 800, "output_tokens": out, "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0}}
    return Judge("s1", fn, led, Answers(tmp_path / "answers.sqlite"), workers=1), calls


RANK = ("rank", {"phrase": "person", "kind": "track", "order": None, "videos": None, "name": "people"})


def JUDGE(limit=2, q="상자를 드나?"):
    return ("judge", {"question": q, "set": "people", "scene_ids": None, "limit": limit, "mode": "crop", "step_ms": 1000})


def test_judge_show_and_finish(tmp_path, led, ws):  # noqa: F811
    judge, calls = judge_of(tmp_path, led)
    scenes, _ = ws.rank("person", "track", None, None)
    a, b = scenes[0].id, scenes[1].id
    chat = FakeChat([ai(("set_mode", {"mode": "one", "reason": "하나면 된다"}), RANK), ai(JUDGE(1)),
                     ai(JUDGE(5)), ai(("show", {"scene_ids": [a, "zzz"], "note": "상자"})),
                     ai(("finish", {"status": "candidates", "summary": "a", "scene_ids": [a]}))])
    v = run(make(chat, led, ws, tmp_path, judge=judge), "상자 든 사람")
    assert v["status"] == "done" and v["mode"] == "one"
    assert calls == [a, b]  # 두 번째 judge는 이미 본 a를 건너뛴다
    assert set(v["verdicts"]) == {a, b} and v["verdicts"][a]["answer"] == "yes"
    assert v["shown"] == {a: "상자"}
    res = json.loads(next(m for m in reversed(chat.seen[2]) if isinstance(m, ToolMessage)).content.split("\n")[0])
    assert res["judged"] == 1 and res["yes_or_unsure"][0]["id"] == a and res["not_judged_yet"] == 1
    show = json.loads(next(m for m in reversed(chat.seen[4]) if isinstance(m, ToolMessage)).content.split("\n")[0])
    assert show == {"shown": 1, "unknown_ids": ["zzz"]}
    assert Loop.budget_question(v) == "장면 2개 확인. 더 찾아볼까요?"
    assert led.summary("s1")["photos"] >= 2


def test_judge_budget_hit_asks_then_continues(tmp_path, led, ws):  # noqa: F811
    judge, calls = judge_of(tmp_path, led, out=3000)
    chat = FakeChat([ai(RANK, inp=100, out=100), ai(JUDGE(2), inp=100, out=100),
                     ai(text="끝", inp=100, out=100)])
    loop = make(chat, led, ws, tmp_path, judge=judge, max_output=1000)
    # 계획 실제 0.6원씩, 판단 예약 약 8.3원·실제 15.8원. 한도 72원 → 쓸 수 있는 22원: 판단은 하나만
    v = run(loop, "x", limit_krw=72)
    assert v["question"]["kind"] == "budget" and len(calls) == 1
    assert v["question"]["message"] == "장면 1개 확인, 1개 남음. 더 찾아볼까요?"
    assert len(chat.seen) == 2  # 묻기 전에는 계획 LLM을 다시 부르지 않는다
    v = run(loop, "x", reply={"more": True})
    assert v["status"] == "answered"
    tm = json.loads(next(m for m in chat.seen[2] if isinstance(m, ToolMessage) and m.name == "judge").content
                    .split("\n")[0])
    assert "한도" in tm["stopped"]


def test_ask_tool_waits_for_the_answer(tmp_path, led, ws):  # noqa: F811
    chat = FakeChat([ai(("ask", {"question": "어느 문?", "options": ["정문", "후문"]}), ("overview", {})),
                     ai(text="끝")])
    loop = make(chat, led, ws, tmp_path)
    v = run(loop, "x")
    assert v["question"] == {"kind": "question", "message": "어느 문?", "options": ["정문", "후문"], "mode": ""}
    v = run(loop, "x", reply={"answer": "정문", "mode": "one"})
    assert v["status"] == "answered" and v["mode"] == "one"
    tms = {m.name: m.content for m in chat.seen[1] if isinstance(m, ToolMessage)}
    assert tms.keys() == {"ask", "overview"} and "정문" in tms["ask"] and "하나 찾기" in tms["ask"]


def test_crash_during_judge_does_not_resend(tmp_path, led, ws):  # noqa: F811
    judge, calls = judge_of(tmp_path, led, crash_on=2)
    chat = FakeChat([ai(RANK), ai(JUDGE(2)), ai(text="끝")])
    loop = make(chat, led, ws, tmp_path, judge=judge)
    with pytest.raises(Crash):
        run(loop, "x")
    assert len(calls) == 2 and led.summary("s1")["pending"] == 1
    v = run(loop, "x")
    assert v["status"] == "answered"
    assert len(calls) == 3 and calls[2] == calls[1]  # 첫 장면은 저장한 답을 쓰고, 죽은 장면만 다시 보냈다
    assert len(chat.seen) == 3 and led.summary("s1")["pending"] == 0


def test_step_limit(tmp_path, led, ws):  # noqa: F811
    chat = FakeChat([ai(("overview", {})) for _ in range(5)])
    v = run(make(chat, led, ws, tmp_path, max_steps=2), "x")
    assert v["status"] == "steps" and v["steps"] == 2 and len(chat.seen) == 2


class FakeSandbox:
    def __init__(self, result=None, seconds=3.0):
        self.calls, self.result, self.seconds = [], result, seconds

    def run(self, code, data, timeout_s, gpu):
        from cctv.finder.sandbox import CodeRun
        self.calls.append((code, sorted(data), timeout_s, gpu))
        return CodeRun(0, self.seconds, False, "done", "", self.result)


def CODE(timeout_s=60, gpu=False, name="near_door"):
    return ("run_code", {"purpose": "문 앞에 5초 넘게 머문 트랙", "code": "print(1)", "videos": None,
                         "timeout_s": timeout_s, "gpu": gpu, "name": name})


def test_run_code_makes_a_set_and_logs_gpu(tmp_path, led, ws):  # noqa: F811
    sb = FakeSandbox({"count": 2, "scenes": [{"video": VIDEO, "start_ms": 1000, "end_ms": 4000, "box": None},
                                             {"video": "nope", "start_ms": 0, "end_ms": 1}]})
    chat = FakeChat([ai(CODE(gpu=True)), ai(text="끝")])
    v = run(make(chat, led, ws, tmp_path, sandbox=sb), "x")
    assert v["status"] == "answered" and len(v["sets"]["near_door"]) == 1
    _code, data, timeout_s, gpu = sb.calls[0]
    assert "/data/manifest.json" in data and gpu and timeout_s == 60
    res = json.loads(next(m for m in chat.seen[1] if isinstance(m, ToolMessage)).content.split("\n")[0])
    assert res["result"] == {"count": 2} and res["set"]["count"] == 1 and len(res["set"]["rejected"]) == 1
    assert led.summary("s1")["gpu_s"] == 3.0


def test_long_gpu_run_asks_first(tmp_path, led, ws):  # noqa: F811
    sb = FakeSandbox({"n": 1})
    second = ai(CODE(timeout_s=3000, gpu=True))
    second.tool_calls[0]["id"] = "c9-run_code"  # 실제 API의 호출 id는 매번 다르다
    chat = FakeChat([ai(CODE(timeout_s=3000, gpu=True)), second, ai(text="끝")])
    loop = make(chat, led, ws, tmp_path, sandbox=sb)
    v = run(loop, "x")
    assert v["question"]["kind"] == "gpu" and v["question"]["message"] == "GPU 작업이 최대 50분 걸릴 수 있어요. 진행할까요?"
    assert sb.calls == []
    v = run(loop, "x", reply={"ok": True})
    assert len(sb.calls) == 1 and v["question"]["kind"] == "gpu"  # 두 번째 호출은 다시 묻는다
    v = run(loop, "x", reply={"ok": False})
    assert v["status"] == "answered" and len(sb.calls) == 1
    refused = next(m for m in chat.seen[2] if isinstance(m, ToolMessage) and m.tool_call_id.endswith("run_code")
                   and "허락하지" in m.content)
    assert refused
    short = FakeChat([ai(CODE(timeout_s=3000, gpu=False)), ai(text="끝")])  # CPU면 묻지 않는다
    assert "question" not in run(Loop("s2", short, led, ws, out_dir=tmp_path / "r2", sandbox=sb), "x")


@pytest.mark.skipif(bool(__import__("cctv.finder.sandbox", fromlist=["x"]).available()), reason="격리 실행 불가")
def test_run_code_for_real_reads_the_manifest(tmp_path, led, ws):  # noqa: F811
    from cctv.finder.sandbox import Sandbox
    code = """import json
m = json.load(open('/data/manifest.json'))
v, item = next(iter(m['videos'].items()))
tracks = json.load(open(item['tracks']))['tracks']
scenes = [{'video': v, 'start_ms': t['start_ms'], 'end_ms': t['end_ms'], 'track': t['id'], 'box': None} for t in tracks]
open('/work/result.json', 'w').write(json.dumps({'scenes': scenes, 'n': len(tracks)}))
"""
    chat = FakeChat([ai(("run_code", {"purpose": "트랙 전부", "code": code, "videos": None, "timeout_s": 60,
                                      "gpu": False, "name": None})), ai(text="끝")])
    v = run(make(chat, led, ws, tmp_path, sandbox=Sandbox(tmp_path / "code", mem_gb=2)), "x")
    res = json.loads(next(m for m in chat.seen[1] if isinstance(m, ToolMessage)).content.split("\n")[0])
    assert res["exit"] == 0, res
    (sid,) = v["sets"]["code1"]
    assert v["scenes"][sid]["track"] == "t1" and v["scenes"][sid]["end_ms"] == 4000


def SCOPE(**kw):
    return ("set_scope", {"videos": [VIDEO], "start_ms": None, "end_ms": None, "scan": "tracks", "step_ms": 500,
                          "sets": ["people"], "gap_samples": 2, "criteria": "사람 장면 전부와 빈 구간 2개"} | kw)


def tool_result(chat, i, name):
    m = next(m for m in reversed(chat.seen[i]) if isinstance(m, ToolMessage) and m.name == name)
    return m.content.split("\n[비용]")[0]


def ALL_SET():
    """run_code가 영상 전체에서 빠짐없이 뽑은 묶음 people_all(장면 2개)."""
    return FakeSandbox({"scenes": [{"video": VIDEO, "start_ms": 1000, "end_ms": 2000, "box": None},
                                   {"video": VIDEO, "start_ms": 3000, "end_ms": 4000, "box": None}]})


def test_check_all_refuses_finish_until_the_scope_is_covered(tmp_path, led, ws):  # noqa: F811
    judge, calls = judge_of(tmp_path, led, answer=lambda ps: "no")
    fin = ("finish", {"status": "not_found", "summary": "이 범위에서 못 찾음", "scene_ids": []})
    gaps_q = "사람이 무거운 물건을 드나?"
    chat = FakeChat([
        ai(("set_mode", {"mode": "all", "reason": "전부"}), RANK, CODE(name="people_all"), SCOPE(),
           SCOPE(sets=["people_all"])),
        ai(fin),  # 거절: 아직 판단도 표본도 없다
        ai(("judge", {"question": "상자를 드나?", "set": "people_all", "scene_ids": None, "limit": 40,
                      "mode": "crop", "step_ms": 1000})),
        ai(("sample_gaps", {"n": 2})),
        ai(("judge", {"question": gaps_q, "set": "gaps", "scene_ids": None, "limit": 40, "mode": "frame",
                      "step_ms": 1000})),
        ai(("coverage", {})),
        ai(fin),  # 기준은 채웠다: 그래도 못 찾았으니 먼저 묻는다
        ai(fin),
    ])
    loop = make(chat, led, ws, tmp_path, judge=judge, sandbox=ALL_SET())
    v = run(loop, "무거운 물건 든 사람 전부")
    assert v["question"]["message"] == "장면 4개 확인. 아직 못 찾았어요. 더 찾아볼까요?"
    v = run(loop, "x", reply={"more": False})
    assert v["status"] == "done" and v["mode"] == "all"
    scopes = [json.loads(m.content) for m in chat.seen[1] if isinstance(m, ToolMessage) and m.name == "set_scope"]
    assert "일부만 담은 묶음" in scopes[0]["error"] and "rank" in scopes[0]["error"]  # rank 상위 300개는 안 된다
    assert scopes[1]["scope"]["sets"] == ["people_all"] and len(scopes[1]["coverage"]["missing"]) == 2
    refused = json.loads(tool_result(chat, 2, "finish"))
    assert "기준을 아직 못 채웠다" in refused["error"] and "stopped" in refused["error"]
    gaps = json.loads(tool_result(chat, 4, "sample_gaps"))
    assert gaps["added"] == 2 and len(v["sets"]["gaps"]) == 2
    cov = json.loads(tool_result(chat, 6, "coverage"))
    assert cov["missing"] == [] and cov["gaps"]["upper_95"] == 0.776
    r = v["result"]
    assert r["status"] == "not_found" and r["mode"] == "all" and r["coverage"]["videos"][VIDEO]["judged"] == 2
    assert len(calls) == 4 and Loop.budget_question(v) == "장면 4개 확인. 더 찾아볼까요?"


def test_check_all_needs_a_set_and_unsure_scenes_must_be_resolved(tmp_path, led, ws):  # noqa: F811
    judge, _ = judge_of(tmp_path, led, answer=lambda ps: "unsure")
    chat = FakeChat([
        ai(("set_mode", {"mode": "all", "reason": "전부"}), CODE(name="people_all"), SCOPE(sets=[]),
           SCOPE(sets=["people_all"], gap_samples=0)),
        ai(("judge", {"question": "상자를 드나?", "set": "people_all", "scene_ids": None, "limit": 40,
                      "mode": "crop", "step_ms": 1000}), ("coverage", {})),
        ai(text="끝"),
    ])
    loop = make(chat, led, ws, tmp_path, judge=judge, sandbox=ALL_SET())
    first = run(loop, "x")
    scopes = [json.loads(m.content) for m in chat.seen[1] if isinstance(m, ToolMessage) and m.name == "set_scope"]
    assert "하나 이상 필요" in scopes[0]["error"]
    cov = json.loads(tool_result(chat, 2, "coverage"))
    assert cov["unsure"] == 2 and any("모름으로 남은 장면 2개" in m for m in cov["missing"])
    jr = json.loads(tool_result(chat, 2, "judge"))
    assert "모름이" not in jr.get("note", "")  # 5개 미만이면 안내하지 않는다
    assert first["status"] == "answered"
    from cctv.finder.coverage import coverage
    after = {**first, "shown": dict.fromkeys(first["sets"]["people_all"], "")}
    assert coverage(after, ws)["missing"] == []  # 사람에게 보여 주면 다 본 것으로 친다


def test_check_all_can_always_stop_with_partial_coverage(tmp_path, led, ws):  # noqa: F811
    stop = ("finish", {"status": "stopped", "summary": "여기까지만 봤다", "scene_ids": []})
    chat = FakeChat([ai(("set_mode", {"mode": "all", "reason": "전부"}), CODE(name="people_all"),
                        SCOPE(sets=["people_all"])), ai(stop), ai(stop)])
    loop = make(chat, led, ws, tmp_path, sandbox=ALL_SET())
    assert run(loop, "x")["question"]["kind"] == "budget"  # 멈추기 전에도 묻는다
    v = run(loop, "x", reply={"more": False})
    assert v["result"]["status"] == "stopped" and len(v["result"]["coverage"]["missing"]) == 2


def test_many_unsure_answers_get_a_hint(tmp_path, led, ws):  # noqa: F811
    judge, _ = judge_of(tmp_path, led, answer=lambda ps: "unsure")
    sb = FakeSandbox({"scenes": [{"video": VIDEO, "start_ms": 1000 * i, "end_ms": 1000 * i + 900, "box": None}
                                 for i in range(6)]})
    chat = FakeChat([ai(CODE(name="six")), ai(("judge", {"question": "q", "set": "six", "scene_ids": None,
                                                          "limit": 40, "mode": "frame", "step_ms": 500})),
                     ai(text="끝")])
    run(make(chat, led, ws, tmp_path, judge=judge, sandbox=sb), "x")
    jr = json.loads(tool_result(chat, 2, "judge"))
    assert jr["judged"] == 6 and "모름이 6개 중 6개" in jr["note"] and "show" in jr["note"]


def test_scan_pose_saves_reuses_and_asks_when_long(tmp_path, led, ws, monkeypatch):  # noqa: F811
    from cctv.finder import pose

    runs = []

    def fake_run_scan(source, todo, step, timeout_s):
        runs.append((todo, step))
        return [[s, [[0.9, 1, 2, 3, 4]]] for s, _ in todo], 12.5

    monkeypatch.setattr(pose, "run_scan", fake_run_scan)
    scan = ("scan_pose", {"videos": None, "start_ms": 0, "end_ms": 4000, "step_ms": 500})
    chat = FakeChat([ai(scan), ai(("scan_pose", {"videos": [VIDEO], "start_ms": 2000, "end_ms": 8000, "step_ms": 500})),
                     ai(text="끝")])
    v = run(make(chat, led, ws, tmp_path), "x")
    assert v["status"] == "answered"
    assert runs == [([(0.0, 4000.0)], 500.0), ([(4000.0, 8000.0)], 500.0)]  # 두 번째는 훑은 곳을 뺀다
    data = pose.load(pose.pose_path(VIDEO, ws.pose_dir))
    assert pose.scanned(data, 500) == [(0.0, 8000.0)]
    assert led.summary("s1")["gpu_s"] == 25.0
    assert "/data/cache/pose/" + VIDEO + ".json" in ws.code_data(None, tmp_path / "m")
    monkeypatch.setattr(type(ws), "pose_estimate_s", lambda self, args: 4000.0)
    chat2 = FakeChat([ai(("scan_pose", {"videos": None, "start_ms": None, "end_ms": None, "step_ms": 500})),
                      ai(text="끝")])
    loop = Loop("s2", chat2, led, ws, out_dir=tmp_path / "r2")
    q = run(loop, "x")["question"]
    assert q["kind"] == "gpu" and q["message"] == "자세 훑기에 약 67분 걸릴 것 같아요. 진행할까요?"
    v = run(loop, "x", reply={"ok": False})
    assert v["status"] == "answered" and "허락하지" in tool_result(chat2, 1, "scan_pose") and len(runs) == 2



def _judged_then_ask(tmp_path, led, ws, box, mode, rest=()):  # noqa: F811
    judge, _ = judge_of(tmp_path, led)
    chat = FakeChat([ai(RANK), ai(JUDGE(1)), ai(("ask", {"question": "더 볼까요?", "options": ["예"]})), *rest])
    loop = make(chat, led, ws, tmp_path, judge=judge, inbox=lambda: box)
    states: list = []
    v = run(loop, "상자", mode=mode, on_state=states.append)
    assert v["question"]["kind"] == "question" and len(chat.seen) == 3
    return loop, chat, v, states


def test_preset_mode_state_stream_and_verdict_photos(tmp_path, led, ws):  # noqa: F811
    _, chat, v, states = _judged_then_ask(tmp_path, led, ws, {}, "all")
    assert "끝까지 확인(all)로 정했다" in chat.seen[0][1].content and v["mode"] == "all"
    a = next(iter(v["verdicts"]))
    assert v["verdicts"][a]["photos"] and all(p.endswith(".jpg") for p in v["verdicts"][a]["photos"])
    assert len(states) >= 3 and states[-1]["verdicts"] == v["verdicts"]


def test_inbox_confirm_ends_a_find_one_search_without_the_planner(tmp_path, led, ws):  # noqa: F811
    box: dict = {}
    loop, chat, v, _ = _judged_then_ask(tmp_path, led, ws, box, "one")
    a = next(iter(v["verdicts"]))
    box.update(confirmed=[a])
    v = run(loop, "상자", reply={"answer": "예"})
    assert len(chat.seen) == 3  # 계획 LLM을 다시 부르지 않았다
    assert v["status"] == "done" and v["confirmed"] == {a: True}
    assert v["result"]["status"] == "candidates" and v["result"]["scene_ids"][0] == a
    assert v["result"]["summary"] == "사람이 찾는 장면을 확인했다."


def test_inbox_confirm_in_check_all_is_a_note_for_the_planner(tmp_path, led, ws):  # noqa: F811
    box: dict = {}
    loop, chat, v, _ = _judged_then_ask(tmp_path, led, ws, box, "all", [ai(text="끝"), ai(text="또")])
    a = next(iter(v["verdicts"]))
    box.update(mode="all", confirmed=[a, "없는장면"])
    v = run(loop, "상자", reply={"answer": "예"})
    assert v["status"] == "answered" and v["confirmed"] == {a: True} and v["mode"] == "all"
    note = chat.seen[3][-1]  # 메모는 이번 계획 입력의 맨 끝에 붙는다
    assert isinstance(note, HumanMessage) and f"장면 {a}이(가) 찾는 장면이 맞다" in note.content
    assert "없는장면" not in note.content


def test_inbox_mode_change_is_a_note_and_changes_the_mode(tmp_path, led, ws):  # noqa: F811
    box: dict = {}
    loop, chat, v, _ = _judged_then_ask(tmp_path, led, ws, box, "", [ai(text="끝")])
    assert v["mode"] == ""
    box.update(mode="all", confirmed=[])
    v = run(loop, "상자", reply={"answer": "예"})
    assert v["mode"] == "all"
    assert chat.seen[3][-1].content == "사용자가 검색 방식을 끝까지 확인(all)로 바꿨다."


def test_not_found_asks_first_and_more_continues_without_raising_when_money_is_left(tmp_path, led, ws):  # noqa: F811
    nf = ("finish", {"status": "not_found", "summary": "없다", "scene_ids": []})
    empty = ("finish", {"status": "candidates", "summary": "", "scene_ids": []})
    chat = FakeChat([ai(nf), ai(empty), ai(nf)])
    loop = make(chat, led, ws, tmp_path)
    v = run(loop, "x")
    assert v["question"] == {"kind": "budget", "message": "장면 0개 확인. 아직 못 찾았어요. 더 찾아볼까요?",
                             "options": ["더 찾기", "그만"], "mode": ""}
    assert json.loads(chat_tool(chat, loop, "finish"))["ok"] is False
    v = run(loop, "x", reply={"more": True})
    assert "더 찾기를 원한다" in chat.seen[1][-1].content
    assert v["question"]["kind"] == "budget"  # 후보 없는 candidates도 묻는다
    assert led.summary("s1")["limit_krw"] == 1000  # 남은 돈이 충분해 올리지 않았다
    v = run(loop, "x", reply={"more": False})
    assert v["status"] == "done" and v["result"]["status"] == "not_found" and len(chat.seen) == 3


def test_more_raises_the_limit_when_little_is_left(tmp_path, led, ws):  # noqa: F811
    nf = ("finish", {"status": "not_found", "summary": "없다", "scene_ids": []})
    chat = FakeChat([ai(nf), ai(text="끝")])
    loop = make(chat, led, ws, tmp_path)
    run(loop, "x", limit_krw=300)
    run(loop, "x", reply={"more": True})
    assert led.summary("s1")["limit_krw"] == 1300


def chat_tool(chat, loop, name):
    """그래프 상태의 마지막 도구 결과(name)의 글."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    conn = sqlite3.connect(loop.dir / "graph.sqlite", check_same_thread=False)
    try:
        snap = loop.build(SqliteSaver(conn)).get_state({"configurable": {"thread_id": loop.id}})
    finally:
        conn.close()
    return next(m.content for m in reversed(snap.values["messages"]) if isinstance(m, ToolMessage) and m.name == name)


def test_check_all_with_local_judge_shows_a_no_sample_without_blocking(tmp_path, led, ws):  # noqa: F811
    from cctv.finder.coverage import NO_SAMPLE_NOTE

    judge, calls = judge_of(tmp_path, led, answer=lambda ps: "no")
    judge.local = True  # 로컬 판단(Qwen3.6)처럼
    fin = ("finish", {"status": "not_found", "summary": "이 범위에서 못 찾음", "scene_ids": []})
    chat = FakeChat([
        ai(("set_mode", {"mode": "all", "reason": "전부"}), RANK, CODE(name="people_all"), SCOPE(sets=["people_all"])),
        ai(("judge", {"question": "상자를 드나?", "set": "people_all", "scene_ids": None, "limit": 40,
                      "mode": "crop", "step_ms": 1000})),
        ai(("sample_gaps", {"n": 2})),
        ai(("judge", {"question": "상자를 드나?", "set": "gaps", "scene_ids": None, "limit": 40, "mode": "frame",
                      "step_ms": 1000})),
        ai(fin),  # 못 찾았으니 먼저 묻는다(표본은 아직 고르지 않는다)
        ai(fin),
    ])
    loop = make(chat, led, ws, tmp_path, judge=judge, sandbox=ALL_SET())
    v = run(loop, "무거운 물건 든 사람 전부")
    assert v["question"]["kind"] == "budget" and not v.get("no_sample")
    v = run(loop, "x", reply={"more": False})
    assert v["status"] == "done" and len(calls) == 4
    nos = v["sets"]["people_all"] + v["sets"]["gaps"]
    assert sorted(v["no_sample"]) == sorted(nos)  # no가 4개뿐이라 모두(최소 5개)
    assert all(v["shown"][i] == NO_SAMPLE_NOTE for i in nos)
    r = v["result"]
    assert r["no_sample"] == v["no_sample"] and r["coverage"]["no_sample"] == {"shown": 4, "no_total": 4}
    assert "Qwen3.6" in chat.seen[0][0].content and "terra" not in chat.seen[0][0].content


def test_no_sample_size_and_seed():
    from cctv.finder.coverage import no_sample

    def state(n_no, n_yes=3):
        v = {f"n{i}": {"answer": "no"} for i in range(n_no)} | {f"y{i}": {"answer": "yes"} for i in range(n_yes)}
        return {"verdicts": v}

    assert len(no_sample(state(3), "s")) == 3
    assert len(no_sample(state(30), "s")) == 5
    assert len(no_sample(state(120), "s")) == 12
    assert len(no_sample(state(500), "s")) == 20
    assert no_sample(state(120), "s") == no_sample(state(120), "s") != no_sample(state(120), "t")
    assert all(i.startswith("n") for i in no_sample(state(50), "s"))


def test_terra_judge_prompt_and_no_sample_off(tmp_path, led, ws):  # noqa: F811
    from cctv.finder.loop import first_messages

    assert "terra" in first_messages("x", 1000)[0].content and "JUDGE_TERRA" not in first_messages("x", 1000)[0].content
    judge, _ = judge_of(tmp_path, led, answer=lambda ps: "no")
    assert not judge.local
    chat = FakeChat([ai(("set_mode", {"mode": "all", "reason": "전부"}), RANK, CODE(name="people_all"),
                        SCOPE(sets=["people_all"], gap_samples=0)),
                     ai(("judge", {"question": "q", "set": "people_all", "scene_ids": None, "limit": 40,
                                   "mode": "crop", "step_ms": 1000})),
                     ai(("finish", {"status": "stopped", "summary": "s", "scene_ids": []})),
                     ai(("finish", {"status": "stopped", "summary": "s", "scene_ids": []}))])
    loop = make(chat, led, ws, tmp_path, judge=judge, sandbox=ALL_SET())
    run(loop, "x")
    v = run(loop, "x", reply={"more": False})
    assert v["status"] == "done" and "no_sample" not in v["result"] and v["shown"] == {}


def test_max_gap_of_photo_shots():
    from cctv.finder.loop import _max_gap
    from cctv.finder.photos import Photo, Shot

    ps = [Photo(f"p{i}.jpg", "v", "s", (Shot(ms, None),), (1, 1), (1, 1)) for i, ms in enumerate([0, 500, 2500, 3000])]
    assert _max_gap(ps) == 2000
    assert _max_gap(ps[:1]) == 0


def test_judge_warns_when_shots_are_far_apart(tmp_path, led, ws):  # noqa: F811
    judge, _ = judge_of(tmp_path, led)
    wide = ("judge", {"question": "상자를 드나?", "set": "people", "scene_ids": None, "limit": 1, "mode": "crop",
                      "step_ms": 2000})
    chat = FakeChat([ai(RANK), ai(wide), ai(JUDGE(1, q="다른 질문")), ai(text="끝")])
    run(make(chat, led, ws, tmp_path, judge=judge), "상자 든 사람")
    first = json.loads(next(m for m in reversed(chat.seen[2]) if isinstance(m, ToolMessage)).content.split("\n")[0])
    second = json.loads(next(m for m in reversed(chat.seen[3]) if isinstance(m, ToolMessage)).content.split("\n")[0])
    assert "gap_warning" in first and "1장면" in first["gap_warning"]
    assert "gap_warning" not in second
