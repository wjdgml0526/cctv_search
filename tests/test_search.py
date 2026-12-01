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
