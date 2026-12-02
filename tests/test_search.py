import math
from pathlib import Path

import pytest

from cctv.llm import yes_share
from cctv.search import order_candidates, save_markdown, search, validate_query
from cctv.track import Track


def _t(tid, cls, moved=True, grid="g.jpg", start=0.0):
    return Track(tid, cls, 0.9, start, start + 1000.0, moved, "위로", 10, grid=grid if moved else "")


def test_validate_query_drops_unknown_and_duplicates():
    q = validate_query(
        {"targets": ["person", "sofa", "person"], "zones": ["입구", "옥상"], "question": " Q? "},
        zones=["입구"],
    )
    assert q == {"targets": ["person"], "zones": ["입구"], "question": "Q?"}


def test_validate_query_rejects_empty():
    with pytest.raises(ValueError):
        validate_query({"targets": ["sofa"], "zones": [], "question": "Q?"}, [])
    with pytest.raises(ValueError):
        validate_query({"targets": ["person"], "zones": [], "question": ""}, [])


def test_order_candidates_puts_targets_first_without_dropping_others():
    ts = [
        _t("v-000-1", "dog", start=0.0),
        _t("v-000-2", "cat", start=500.0),
        _t("v-000-3", "cat", moved=False),  # 정지 트랙은 격자가 없어 판단할 수 없다
        _t("v-000-4", "cat", start=100.0),
        _t("u-000-5", "car", start=0.0),
    ]
    ids = [t.id for t in order_candidates(ts, ["cat"])]
    assert ids == ["v-000-4", "v-000-2", "u-000-5", "v-000-1"]


def test_yes_share_merges_case_and_space_variants():
    lp = math.log
    p, mass = yes_share([("yes", lp(0.5)), ("Yes", lp(0.1)), (" no", lp(0.2)), ("The", lp(0.2))], "yes")
    assert abs(p - 0.75) < 1e-9 and abs(mass - 0.8) < 1e-9


def test_yes_share_falls_back_to_chosen_answer():
    assert yes_share([("The", 0.0)], "no") == (0.0, 0.0)
    assert yes_share([("The", 0.0)], "yes") == (1.0, 0.0)


class FakeLLM:
    model = "fake"

    def json(self, messages, schema, max_tokens=300):
        return {"targets": ["person"], "zones": [], "question": "Is this X?"}

    def yes_prob(self, messages):
        # 트랙 id를 알 수 없으니 이미지 경로로 답을 정한다: y.jpg(base64 "eWVz")만 yes
        url = messages[1]["content"][0]["image_url"]["url"]
        return (0.9, 1.0, "r") if url.endswith("eWVz") else (0.2, 1.0, "")


def _grids(tmp_path):
    yes, no = tmp_path / "y.jpg", tmp_path / "n.jpg"
    yes.write_bytes(b"yes")  # base64 "eWVz"
    no.write_bytes(b"no")
    return str(yes), str(no)


def test_search_scores_all_classes_and_keeps_reason(tmp_path):
    yes, no = _grids(tmp_path)
    ts = [_t("v-000-1", "person", grid=no), _t("v-000-2", "dog", grid=yes)]
    seen = []
    res = search(FakeLLM(), "사람", ts, workers=2, on_result=seen.append)
    assert res["query"]["targets"] == ["person"]
    # 라벨이 targets에 없는 dog도 판단하고, 점수 높은 순으로 정렬한다
    assert [r["track_id"] for r in res["results"]] == ["v-000-2", "v-000-1"]
    top, low = res["results"]
    assert top["match"] and top["p_match"] == 0.9 and top["reason"] == "r" and not top["target"]
    assert low["match"] is False and low["reason"] == ""
    assert len(seen) == 2


def test_search_budget_judges_in_order_and_counts_left(tmp_path):
    yes, no = _grids(tmp_path)
    ts = [
        _t("v-000-1", "dog", grid=yes),
        _t("v-000-2", "person", grid=no, start=0.0),
        _t("v-000-3", "person", grid=no, start=10.0),
    ]
    res = search(FakeLLM(), "사람", ts, workers=1, budget=1)
    assert [r["track_id"] for r in res["results"]] == ["v-000-2"]
    assert res["candidates"] == 3 and res["left"] == {"target": 1, "other": 1}


class FailingLLM(FakeLLM):
    def yes_prob(self, messages):
        if messages[1]["content"][0]["image_url"]["url"].endswith("eWVz"):
            raise ValueError("server down")
        return super().yes_prob(messages)


def test_search_records_judge_error_last(tmp_path):
    yes, no = _grids(tmp_path)
    ts = [_t("v-000-1", "person", grid=yes), _t("v-000-2", "person", grid=no)]
    res = search(FailingLLM(), "사람", ts, workers=2)
    assert [r["track_id"] for r in res["results"]] == ["v-000-2", "v-000-1"]
    failed = res["results"][-1]
    assert failed["match"] is None and failed["p_match"] is None and "ValueError" in failed["error"]


def test_save_markdown_keeps_top_and_links_grids(tmp_path):
    yes, no = _grids(tmp_path)
    ts = [_t("v-000-1", "person", grid=no), _t("v-000-2", "dog", grid=yes)]
    res = search(FakeLLM(), "사람", ts, workers=1)
    out = tmp_path / "outputs" / "search"
    out.mkdir(parents=True)
    md = save_markdown(res, out / "r.json", top=1)
    text = md.read_text()
    assert md.name == "r.md"
    assert "v-000-2" in text and "v-000-1" not in text  # 상위 1개만
    link = text.split("![](")[1].split(")")[0]
    assert (md.parent / link).resolve() == Path(yes).resolve()  # md 기준 상대 경로


def _p(tid, cls, group, static=False, grids=("g.jpg",), start=0.0):
    t = Track(tid, cls, 0.9, start, start + 1000.0, False, "제자리", 10)
    t.group, t.static, t.grids, t.grid = group, static, list(grids), grids[0] if grids else ""
    return t


def test_order_groups_static_and_round_robin_videos():
    ts = [
        _p("a-000-1", "person", 3),
        _p("a-000-2", "car", 1, static=True),
        _p("a-000-3", "person", 2),
        _p("a-000-4", "person", 1, start=0),
        _p("a-000-5", "person", 1, start=10),
        _p("b-000-1", "person", 1, start=99),
        _p("b-000-2", "person", 1, grids=()),  # 격자 없음: 후보 아님
    ]
    got = [t.id for t in order_candidates(ts, ["person"])]
    # ① 안에서 영상 a, b를 번갈아 → ① 정지 → ② → ③
    assert got == ["a-000-4", "b-000-1", "a-000-5", "a-000-2", "a-000-3", "a-000-1"]


def test_search_scores_max_window_and_budget_counts_grids(tmp_path):
    yes, no = _grids(tmp_path)
    ts = [_p("v-000-1", "person", 1, grids=(no, yes, no)), _p("v-000-2", "person", 1, grids=(no,))]
    res = search(FakeLLM(), "사람", ts, workers=1, budget=2)
    (r,) = res["results"]  # 예산 2장이 첫 트랙의 창 2개에 쓰였다
    assert r["track_id"] == "v-000-1" and r["p_match"] == 0.9 and r["window"] == 1 and r["grid"] == yes
    assert r["window_p"] == [0.2, 0.9] and res["judged_grids"] == 2


def test_widen_if_none_stops_when_targets_match(tmp_path):
    yes, _ = _grids(tmp_path)
    ts = [_t("v-000-1", "person", grid=yes), _t("v-000-2", "dog", grid=yes)]
    res = search(FakeLLM(), "사람", ts, workers=1)
    # person에서 찾았으니 dog로 넓히지 않는다
    assert [r["track_id"] for r in res["results"]] == ["v-000-1"]
    assert res["stages"] == 1 and res["left"] == {"target": 0, "other": 1}


def test_widen_never_and_always(tmp_path):
    yes, no = _grids(tmp_path)
    ts = [_t("v-000-1", "person", grid=no), _t("v-000-2", "dog", grid=yes)]
    never = search(FakeLLM(), "사람", ts, workers=1, widen="never")
    assert [r["track_id"] for r in never["results"]] == ["v-000-1"]
    both = search(FakeLLM(), "사람", [_t("v-000-1", "person", grid=yes), ts[1]], workers=1, widen="always")
    assert len(both["results"]) == 2 and both["stages"] == 1
    with pytest.raises(ValueError):
        search(FakeLLM(), "사람", ts, widen="sometimes")


def test_widen_if_none_moves_to_other_classes_with_stage(tmp_path):
    yes, no = _grids(tmp_path)
    ts = [_t("v-000-1", "person", grid=no), _t("v-000-2", "dog", grid=yes)]
    res = search(FakeLLM(), "사람", ts, workers=1)
    assert {r["track_id"]: r["stage"] for r in res["results"]} == {"v-000-2": 2, "v-000-1": 1}
    assert res["stages"] == 2


class AttrLLM:
    model = "fake-attr"

    def __init__(self):
        self.schemas = []

    def json(self, messages, schema, max_tokens=300):
        self.schemas.append(schema)
        if messages[0]["content"].startswith("You turn"):
            assert "subject" in schema["properties"]
            return {"targets": ["person"], "zones": [], "question": "q", "subject": " 사람 ",
                    "attributes": ["흰 모자를 썼다", "흰 모자를 썼다", " "]}
        url = messages[1]["content"][0]["image_url"]["url"]
        score = 80 if url.endswith("eWVz") else -5  # 범위 밖 점수는 0~100으로 자른다
        return {"subject": "yes", "attributes": [{"name": "흰 모자를 썼다", "answer": "unclear"}],
                "score": score, "reason": " 모자가 흐리다 "}


def test_attr_mode_scores_from_json_and_keeps_answers(tmp_path):
    yes, no = _grids(tmp_path)
    llm = AttrLLM()
    ts = [_t("v-000-1", "person", grid=no), _t("v-000-2", "person", grid=yes)]
    res = search(llm, "흰 모자 쓴 사람", ts, workers=1, judge_mode="attr")
    q = res["query"]
    assert q["subject"] == "사람" and q["attributes"] == ["흰 모자를 썼다"]
    top, low = res["results"]
    assert top["track_id"] == "v-000-2" and top["p_match"] == 0.8 and top["match"]
    assert top["attributes"] == [{"name": "흰 모자를 썼다", "answer": "unclear"}]
    assert top["reason"] == "모자가 흐리다" and top["subject"] == "yes"
    assert low["p_match"] == 0.0 and not low["match"]
    # 판단 스키마는 조건 이름을 해석에서 나온 것만 허락한다
    judge_schema = llm.schemas[-1]["properties"]["attributes"]["items"]["properties"]["name"]
    assert judge_schema["enum"] == ["흰 모자를 썼다"]


def test_save_markdown_shows_attribute_answers(tmp_path):
    yes, _ = _grids(tmp_path)
    res = search(AttrLLM(), "흰 모자 쓴 사람", [_t("v-000-1", "person", grid=yes)], workers=1, judge_mode="attr")
    md = save_markdown(res, tmp_path / "r.json").read_text()
    assert "대상: 사람, 조건: 흰 모자를 썼다" in md
    assert "대상 yes · 흰 모자를 썼다 unclear" in md


def test_llm_counts_usage_from_responses():
    import threading
    from types import SimpleNamespace

    from cctv.llm import LLM

    llm = LLM.__new__(LLM)  # 서버에 붙지 않고 사용량 세기만 본다
    llm.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    llm._lock = threading.Lock()
    before = dict(llm.usage)
    details = SimpleNamespace(reasoning_tokens=16)
    llm._count(SimpleNamespace(usage=SimpleNamespace(prompt_tokens=581, completion_tokens=26, completion_tokens_details=details)))
    llm._count(SimpleNamespace(usage=None))  # 사용량이 없어도 호출 수는 센다
    assert llm.usage_since(before) == {
        "calls": 2, "prompt_tokens": 581, "completion_tokens": 26, "reasoning_tokens": 16
    }


class ZoneLLM(FakeLLM):
    def json(self, messages, schema, max_tokens=300):
        if "main" in schema["properties"] and "all" in schema["properties"]:
            return {"main": ["주차 칸"], "path": [], "all": False, "reason": "차"}
        return super().json(messages, schema, max_tokens)


ZF = {
    "grid": [8, 6],
    "frame_size": [1920, 1080],
    "zones": [
        {"name": "통로", "desc": "사람이 지나간다", "cells": ["A1", "A2"]},
        {"name": "주차 칸", "desc": "차가 선다", "cells": ["F8"]},
    ],
}


def test_search_zone_stages_in_zone_first_then_widen(tmp_path):
    yes, no = _grids(tmp_path)
    near = [(0.0, 1800, 1000, 1900, 1070)]  # 주차 칸(F8)
    far = [(0.0, 10, 10, 50, 50)]  # 통로(A1)
    a = _t("v-000-1", "person", grid=no)
    a.boxes = near
    b = _t("v-000-2", "dog", grid=no)
    b.boxes = near
    c = _t("v-000-3", "person", grid=yes)
    c.boxes = far
    d = _t("w-000-1", "person", grid=no)  # 구역 파일이 없는 카메라: 구역 안으로 본다
    res = search(ZoneLLM(), "사람", [a, b, c, d], workers=1, zone_files={"CAM": ZF}, camera_of={"v": "CAM"})
    stage = {r["track_id"]: r["stage"] for r in res["results"]}
    # 고른 구역·targets(a, d) → 고른 구역·그 밖(b) → (오가는 길 3·4단계는 비어 있음) → 구역 밖·targets(c, 여기서 찾음)
    assert stage == {"v-000-1": 1, "w-000-1": 1, "v-000-2": 2, "v-000-3": 5}
    assert res["zones_chosen"]["CAM"]["zones"] == ["주차 칸"]
    byid = {r["track_id"]: r for r in res["results"]}
    assert byid["v-000-3"]["zones"] == ["통로"] and not byid["v-000-3"]["in_zone"]
    assert byid["w-000-1"]["zones"] is None and byid["w-000-1"]["in_zone"]
