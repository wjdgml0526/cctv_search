import json

from cctv.finder import run as finder_run
from tests.test_finder_loop import PRICES, RANK, FakeChat, ai
from tests.test_finder_tools import ws  # noqa: F401  (픽스처)


def judge_fn(question, photos):
    return {"answer": "yes", "reason": "상자", "at_ms": None}, {
        "input_tokens": 800, "output_tokens": 50, "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0}}


def test_run_writes_view_stops_on_question_and_resumes_with_reply(tmp_path, ws, monkeypatch):  # noqa: F811
    monkeypatch.setattr(finder_run, "COST_DB", tmp_path / "cost.sqlite")
    real = finder_run.Ledger
    monkeypatch.setattr(finder_run, "Ledger", lambda path: real(path, PRICES))
    d = tmp_path / "web-7"
    d.mkdir()
    (d / "job.json").write_text(json.dumps({"search_id": 7, "prompt": "상자 든 사람", "videos": ws.videos,
                                            "limit_krw": 1000, "mode": "one", "zones_dir": ""}))
    judge = ("judge", {"question": "상자를 드나?", "set": "people", "scene_ids": None, "limit": 1, "mode": "crop",
                       "step_ms": 1000})
    chat = FakeChat([ai(RANK), ai(judge), ai(("ask", {"question": "어느 문?", "options": None}))])
    assert finder_run.main(["--dir", str(d)], chat=chat, judge_fn=judge_fn, ws=ws) == 0
    view = json.loads((d / "view.json").read_text())
    assert view["status"] == "waiting" and view["mode"] == "one"
    assert view["question"]["message"] == "어느 문?" and view["question"]["options"] is None
    [v] = view["verdicts"]
    assert v["answer"] == "yes" and v["video"] == ws.videos[0] and v["photos"]
    assert "krw" not in json.dumps(view) and "원" not in json.dumps(view, ensure_ascii=False)

    # 사람이 장면을 확인했다(inbox) → 답으로 이어 가면 하나 찾기라 계획 LLM 없이 끝난다
    (d / "inbox.json").write_text(json.dumps({"mode": "one", "confirmed": [v["scene_id"]]}))
    assert finder_run.main(["--dir", str(d), "--reply", '{"answer": "정문"}'], chat=chat, judge_fn=judge_fn, ws=ws) == 0
    view = json.loads((d / "view.json").read_text())
    assert view["status"] == "done" and view["question"] is None
    assert view["confirmed"] == [v["scene_id"]] and view["result"]["status"] == "candidates"
    assert len(chat.seen) == 3
