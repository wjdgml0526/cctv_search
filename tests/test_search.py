import pytest

from cctv.search import JUDGE_SCHEMA, JUDGE_SYSTEM, search, select_tracks, validate_query
from cctv.track import Track


def _t(tid, cls, moved=True, grid="g.jpg"):
    return Track(tid, cls, 0.9, 0.0, 1000.0, moved, "위로", 10, grid=grid if moved else "")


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


def test_select_tracks():
    ts = [_t("a", "person"), _t("b", "car"), _t("c", "person", moved=False), _t("d", "suitcase")]
    assert [t.id for t in select_tracks(ts, ["person", "suitcase"])] == ["a", "d"]


class FakeLLM:
    model = "fake"

    def json(self, messages, schema, max_tokens=300):
        if "targets" in schema["properties"]:
            return {"targets": ["person"], "zones": [], "question": "Is it X?"}
        # 판단: 트랙 id를 알 수 없으니 이미지 경로로 답을 정한다
        url = messages[1]["content"][0]["image_url"]["url"]
        return {"match": url.endswith("eWVz"), "confidence": 0.8, "reason": "r"}


def test_search_sorts_matches_first(tmp_path):
    yes, no = tmp_path / "y.jpg", tmp_path / "n.jpg"
    yes.write_bytes(b"yes")  # base64 "eWVz"
    no.write_bytes(b"no")
    ts = [_t("n", "person", grid=str(no)), _t("y", "person", grid=str(yes)), _t("c", "car")]
    res = search(FakeLLM(), "사람", ts, workers=2)
    assert res["query"]["targets"] == ["person"]
    assert [r["track_id"] for r in res["results"]] == ["y", "n"]
    assert res["results"][0]["match"] and not res["results"][1]["match"]


class FailingLLM(FakeLLM):
    def json(self, messages, schema, max_tokens=300):
        if "match" in schema["properties"] and messages[1]["content"][0]["image_url"]["url"].endswith("eWVz"):
            raise ValueError("cut off")
        return super().json(messages, schema, max_tokens)


def test_search_records_judge_error_last(tmp_path):
    yes, no = tmp_path / "y.jpg", tmp_path / "n.jpg"
    yes.write_bytes(b"yes")  # 이 트랙의 판단은 실패한다
    no.write_bytes(b"no")
    ts = [_t("y", "person", grid=str(yes)), _t("n", "person", grid=str(no))]
    res = search(FailingLLM(), "사람", ts, workers=2)
    assert [r["track_id"] for r in res["results"]] == ["n", "y"]
    failed = res["results"][-1]
    assert failed["match"] is None and "ValueError" in failed["error"]


def test_judge_prompt_names_schema_keys_in_order():
    # 스키마는 모델에게 보이지 않는다. 프롬프트가 키를 빠뜨리면 공백 폭주가 난다(2026-11-25)
    keys = list(JUDGE_SCHEMA["properties"])
    pos = [JUDGE_SYSTEM.rfind(k) for k in keys]
    assert all(i >= 0 for i in pos) and pos == sorted(pos)
