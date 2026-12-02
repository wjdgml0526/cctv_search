import json
from types import SimpleNamespace as NS

import pytest

from cctv import ask as ask_mod
from cctv.batch import BatchRun, next_chunk, prepare_of, to_result, writer
from cctv.search import choose_kinds, kind_of, plan_items
from cctv.track import Track


def _t(tid, cls="person", group=1, static=False, light=False, moved=True, n=1, grid="g"):
    return Track(tid, cls, 0.9, 0.0, 1000.0, moved, "위로", 10, group=group, static=static, light=light,
                 grids=[f"{grid}{tid}{i}.jpg" for i in range(n)])


class FakeAPI:
    """보낸 요청마다 scores[custom_id] 점수로 답한다. None이면 실패 줄."""

    def __init__(self, scores):
        self.scores, self.store, self.created = scores, {}, []
        self.files = NS(create=self._file, content=lambda f: NS(text=self.store[f]))
        self.batches = NS(create=self._batch, retrieve=lambda i: self.store[i],
                          list=lambda limit: NS(data=[self.store[i] for i in self.created]))

    def _file(self, file, purpose):
        fid = f"in{len(self.store)}"
        self.store[fid] = file[1].read().decode()
        return NS(id=fid)

    def _batch(self, input_file_id, endpoint, completion_window, metadata):
        out, err = [], []
        for line in self.store[input_file_id].splitlines():
            r = json.loads(line)
            s = self.scores.get(r["custom_id"], 0)
            if s is None:
                err.append(json.dumps({"custom_id": r["custom_id"], "response": None, "error": {"code": "batch_expired"}}))
                continue
            ans = {"subject": "yes", "attributes": [], "score": s, "reason": "r"}
            out.append(json.dumps({"custom_id": r["custom_id"], "response": {"body": {
                "choices": [{"message": {"content": json.dumps(ans)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}}}}))
        bid = f"b{len(self.created)}"
        self.store[bid + "o"], self.store[bid + "e"] = "\n".join(out), "\n".join(err)
        self.store[bid] = NS(id=bid, status="completed", output_file_id=bid + "o" if out else None,
                             error_file_id=bid + "e" if err else None, errors=None, metadata=metadata)
        self.created.append(bid)
        return self.store[bid]


def _setup(tmp_path, stages, scores, answers=(), **kw):
    ts, items = [], []
    for k, s in enumerate(stages):
        t = _t(f"v-000-{k}", grid=str(tmp_path / "x"))
        (tmp_path / f"xv-000-{k}0.jpg").write_bytes(b"i")
        ts.append(t)
        items.append([t.id, t.grids[0], s])
    state = {"prompt": "p", "model": "m", "threshold": 0.5, "query": {"targets": ["person"], "question": "q", "subject": "사람", "attributes": []},
             "zones_chosen": {}, "kinds": {}, "items": items, "chunks": [], "answers": {}, "denied": [], "status": "running",
             "usage": {"batch": {"prompt_tokens": 0, "completion_tokens": 0}}}
    api, asked, ans = FakeAPI(scores), [], list(answers)

    def ask(text, options, **k):
        asked.append(text)
        return [ans.pop(0)]

    run = BatchRun(api, state, tmp_path / "s.batch.json", ask, log=lambda *a: None, poll_s=0, **kw)
    return run, api, asked, writer(ts, tmp_path / "r.json"), ts


def test_next_chunk_stays_in_stage_and_limit():
    st = {"items": [["a", "g", 0]] * 3 + [["b", "g", 1]] * 5, "chunks": []}
    assert next_chunk(st, 2, 0) == [0, 1]
    st["chunks"] = [{"idx": [0, 1]}]
    assert next_chunk(st, 9, 0) == [2]
    assert next_chunk(st, 9, 2) == []


def test_no_match_moves_on_automatically_within_limit(tmp_path):
    run, api, asked, w, _ = _setup(tmp_path, [0, 1, 1], {}, auto_limit=3)
    st = run.run(w)
    assert st["status"] == "not_found" and len(api.created) == 2 and not asked
    assert st["usage"]["batch"] == {"prompt_tokens": 30, "completion_tokens": 6}


def test_asks_before_passing_auto_limit(tmp_path):
    run, api, asked, w, _ = _setup(tmp_path, [0, 1, 1], {}, answers=[1], auto_limit=2)
    assert run.run(w)["status"] == "stopped"
    assert len(api.created) == 1 and "2장" in asked[0]


def test_match_asks_human_found_stops_denied_goes_on(tmp_path):
    run, api, asked, w, _ = _setup(tmp_path, [0, 1], {"0": 80}, answers=[0])
    assert run.run(w)["status"] == "found" and len(api.created) == 1
    run, api, asked, w, ts = _setup(tmp_path, [0, 1], {"0": 80}, answers=[1])
    st = run.run(w)
    assert st["status"] == "not_found" and len(api.created) == 2 and len(asked) == 1  # 같은 후보를 다시 묻지 않는다
    top = to_result(st, ts)["results"][0]
    assert top["track_id"] == "v-000-0" and top["match"]


def test_match_in_last_chunk_still_asked_and_limit_status(tmp_path):
    run, _, asked, w, _ = _setup(tmp_path, [0, 0, 0], {"1": 90}, answers=[1], limit=2)
    assert run.run(w)["status"] == "limit" and len(asked) == 1


def test_failed_resent_only_when_human_agrees(tmp_path):
    run, api, asked, w, _ = _setup(tmp_path, [0, 0], {"1": None}, answers=[1])
    assert run.run(w)["answers"]["1"]["error"] and len(api.created) == 1
    run, api, asked, w, _ = _setup(tmp_path, [0, 0], {"1": None}, answers=[0, 1])
    run.run(w)
    assert len(api.created) == 2 and len(asked) == 2


def test_resume_does_not_send_again(tmp_path):
    run, api, _, w, _ = _setup(tmp_path, [0], {})
    run.submit([0])
    c = run.state["chunks"][0]
    c["batch_id"], c["status"] = None, "submitting"  # 보낸 직후 번호를 못 적고 꺼진 경우
    assert run.run(w)["status"] == "not_found" and len(api.created) == 1


def test_kinds_and_order_drop_nothing():
    ts = [_t("v-000-1", "car", static=True), _t("v-000-2", "", group=3), _t("v-000-3", "car", group=2, light=True),
          _t("v-000-4", "person", moved=False), _t("v-000-5", "car", group=2, static=True), _t("v-000-6", "car")]
    assert [kind_of(t) for t in ts] == ["parked_near_motion", "motion", "light", "still", "parked", "moving"]
    llm = NS(json=lambda m, s, max_tokens: {"order": ["motion", "없는 것"], "reason": ""})
    order = choose_kinds(llm, "q", {})["order"]
    assert order[0] == "motion" and len(order) == 6
    items = plan_items(ts, {"targets": ["person"]}, order, {}, {}, {})
    assert [x[0] for x in items][:2] == ["v-000-4", "v-000-2"] and len(items) == 6


def test_ask_background_waits_for_answer_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ask_mod, "ASK_DIR", tmp_path)
    monkeypatch.setattr(ask_mod.sys, "stdin", None)

    def answer(_):
        ask_mod.put_answer(ask_mod.pending()[0], [1])

    monkeypatch.setattr(ask_mod.time, "sleep", answer)
    assert ask_mod.ask("q", ["a", "b"]) == [1] and not ask_mod.pending()


@pytest.mark.parametrize("text,multi,want", [("1,3", True, [0, 2]), ("2", False, [1]), ("1 2", False, None), ("9", True, None), ("x", True, None)])
def test_parse_numbers(text, multi, want):
    assert ask_mod.parse_numbers(text, 3, multi) == want


def test_asks_before_path_and_outside_only_for_new_states(tmp_path):
    run, api, asked, w, _ = _setup(tmp_path, [2, 4, 6], {}, answers=[0, 1])
    run.state["zone_ask"] = True
    assert run.run(w)["status"] == "stopped" and len(api.created) == 2
    assert "오가는 길" in asked[0] and "구역 밖" in asked[1]
    run, api, asked, w, _ = _setup(tmp_path, [2, 4, 6], {})  # 예전 상태 파일에는 표시가 없다
    assert run.run(w)["status"] == "not_found" and not asked


def test_match_question_is_not_followed_by_zone_question(tmp_path):
    run, _, asked, w, _ = _setup(tmp_path, [2, 4], {"0": 80}, answers=[1])
    run.state["zone_ask"] = True
    assert run.run(w)["status"] == "not_found" and len(asked) == 1 and "오가는 길" in asked[0]


def test_prepare_makes_only_the_chunk_being_sent(tmp_path):
    run, _, _, w, ts = _setup(tmp_path, [2, 3], {})
    made = []
    run.prepare = made.append
    run.run(w)
    assert made == [[ts[0].grids[0]], [ts[1].grids[0]]]


def test_old_state_has_no_prepare():
    assert prepare_of({"items": []}, []) is None
