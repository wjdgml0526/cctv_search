import json
from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from cctv.finder.cost import Ledger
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
    assert tool_msgs[0].name == "overview" and "[비용]" in tool_msgs[0].content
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
    chat.script = [ai(("finish", {"status": "not_found", "summary": "없다", "scene_ids": []}))]
    v = run(loop, "x")
    assert v["status"] == "done" and v["result"]["status"] == "not_found"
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


def test_budget_stops_before_calling(tmp_path, led, ws):  # noqa: F811
    # 한도 80원(남김 50원 → 쓸 수 있는 30원). 첫 호출 예약 약 24원, 실제 16원 → 두 번째 예약이 넘친다
    chat = FakeChat([ai(("overview", {}), inp=1000, out=3000), ai(text="안 불려야 한다")])
    v = run(make(chat, led, ws, tmp_path), "x", limit_krw=80)
    assert v["status"] == "budget" and len(chat.seen) == 1
    assert led.summary("s1")["calls"] == 1


def test_step_limit(tmp_path, led, ws):  # noqa: F811
    chat = FakeChat([ai(("overview", {})) for _ in range(5)])
    v = run(make(chat, led, ws, tmp_path, max_steps=2), "x")
    assert v["status"] == "steps" and v["steps"] == 2 and len(chat.seen) == 2
