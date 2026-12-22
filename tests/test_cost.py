import threading
from decimal import Decimal

import pytest
from openai.types.responses import ResponseUsage

from cctv.finder import cost
from cctv.finder.cost import Ledger, OverBudget

M = "gpt-6.1-terra"
# 시험용 단가: 원_달러 1000, 입력 1, 캐시 읽기 0.05, 캐시 쓰기 1.25, 출력 5(달러/100만 토큰)
PRICES = {"krw_per_usd": Decimal(1000), "models": {M: {
    "input": Decimal(1), "cache_read": Decimal("0.05"), "cache_write": Decimal("1.25"), "output": Decimal(5)}}}


def usage(inp=0, cached=0, write=0, out=0, reasoning=0):
    return {"input_tokens": inp, "output_tokens": out,
            "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": write},
            "output_tokens_details": {"reasoning_tokens": reasoning}}


@pytest.fixture
def led(tmp_path):
    lg = Ledger(tmp_path / "cost.sqlite", PRICES)
    lg.open_search("s1", limit_krw=100)
    yield lg
    lg.close()


def test_load_prices_reads_the_real_file():
    p = cost.load_prices()
    assert p["krw_per_usd"] > 0
    assert p["models"][M] == {"input": Decimal("1.00"), "cache_read": Decimal("0.05"),
                              "cache_write": Decimal("1.25"), "output": Decimal("5.00")}


def test_reserve_takes_the_worst_case(led):
    # 입력 10,000 × 1.25 + 출력 1,000 × 5 = 17,500 → 0.0175달러 → 17.5원
    led.reserve("s1", "plan", M, 10_000, 1_000)
    s = led.summary("s1")
    assert (s["spent_krw"], s["reserved_krw"], s["left_krw"], s["pending"]) == (0, 17.5, 82.5, 1)


def test_over_budget_is_refused_and_not_recorded(led):
    # 한도 100원 - 마무리 몫 50원 = 50원. 입력 40,000 × 1.25 = 50원은 되고, 1원 더는 안 된다
    led.reserve("s1", "judge", M, 40_000, 0)
    with pytest.raises(OverBudget) as e:
        led.reserve("s1", "judge", M, 800, 0)  # 1원
    assert e.value.left_krw == 0
    assert led.summary("s1")["calls"] == 1


def test_finish_share_is_only_for_final_calls(led):
    led.reserve("s1", "judge", M, 40_000, 0)  # 50원, 마무리 몫 앞까지
    with pytest.raises(OverBudget):
        led.reserve("s1", "show", M, 0, 2_000)  # 10원
    led.reserve("s1", "show", M, 0, 2_000, final=True)
    assert led.summary("s1")["left_krw"] == 40


def test_settle_uses_actual_usage(led):
    cid = led.reserve("s1", "plan", M, 10_000, 1_000)
    # 보통 입력 1,500 × 1 + 캐시 읽기 8,000 × 0.05 + 캐시 쓰기 500 × 1.25 + 출력 400 × 5
    # = 1,500 + 400 + 625 + 2,000 = 4,525 → 4.525원
    krw = led.settle(cid, usage(inp=10_000, cached=8_000, write=500, out=400, reasoning=100), result="ok")
    assert krw == 4.525
    s = led.summary("s1")
    assert (s["spent_krw"], s["reserved_krw"], s["pending"]) == (4.525, 0, 0)
    row = led.con.execute("SELECT * FROM calls WHERE id = ?", (cid,)).fetchone()
    assert (row["status"], row["reasoning_tokens"], row["krw_per_usd"]) == ("done", 100, "1000")


def test_settle_accepts_openai_usage_object(led):
    cid = led.reserve("s1", "judge", M, 1_000, 100, photos=1)
    u = ResponseUsage.model_validate(usage(inp=1_000, cached=0, write=0, out=100, reasoning=60) | {"total_tokens": 1_100})
    assert led.settle(cid, u) == 1.5  # 1,000 × 1 + 100 × 5
    assert led.summary("s1")["photos"] == 1


def test_settle_rejects_bad_usage_and_double_settle(led):
    cid = led.reserve("s1", "plan", M, 1_000, 100)
    with pytest.raises(ValueError):
        led.settle(cid, usage(inp=10, cached=20))
    led.settle(cid, usage(inp=1_000, out=10))
    with pytest.raises(ValueError):
        led.settle(cid, usage(inp=1_000, out=10))


def test_failed_call_counts_the_reserved_amount(led):
    cid = led.reserve("s1", "judge", M, 8_000, 0)  # 10원
    led.fail(cid, "timeout")
    assert led.summary("s1")["spent_krw"] == 10


def test_call_refused_before_sending_costs_nothing(led):
    cid = led.reserve("s1", "judge", M, 8_000, 0)
    led.fail(cid, "400 bad request", charged=False)
    s = led.summary("s1")
    assert (s["spent_krw"], s["left_krw"]) == (0, 100)
    with pytest.raises(ValueError):
        led.fail(cid, "again")


def test_restart_keeps_pending_calls_counted_and_recover_fixes_them(tmp_path):
    path = tmp_path / "cost.sqlite"
    a = Ledger(path, PRICES)
    a.open_search("s1", limit_krw=100)
    cid = a.reserve("s1", "judge", M, 8_000, 0)
    a.close()  # 답을 받기 전에 프로세스가 죽었다

    b = Ledger(path, PRICES)
    b.open_search("s1", limit_krw=999)  # 이어 할 때 다시 불러도 한도는 그대로
    assert b.summary("s1")["limit_krw"] == 100
    assert b.summary("s1")["reserved_krw"] == 10
    assert b.recover("s1") == 1
    s = b.summary("s1")
    assert (s["spent_krw"], s["reserved_krw"], s["pending"]) == (10, 0, 0)
    assert b.settle(cid, usage(inp=8_000)) == 8  # 나중에 답을 찾으면 실제 금액으로 고친다
    b.close()


def test_raise_limit_needs_an_open_search_and_is_logged(led):
    led.reserve("s1", "judge", M, 40_000, 0)
    with pytest.raises(OverBudget):
        led.reserve("s1", "judge", M, 8_000, 0)
    led.raise_limit("s1", 1000)
    led.reserve("s1", "judge", M, 8_000, 0)
    assert led.summary("s1")["limit_krw"] == 1100
    assert led.con.execute("SELECT add_mkrw FROM budget_raises").fetchall()[0][0] == 1_000_000
    with pytest.raises(KeyError):
        led.raise_limit("nope")


def test_raise_limit_with_a_key_happens_once(led):
    assert led.raise_limit("s1", 1000, key="ask1") is True
    assert led.raise_limit("s1", 1000, key="ask1") is False  # 이어 하기로 같은 허락이 다시 와도
    assert led.raise_limit("s1", 1000, key="ask2") is True
    assert led.summary("s1")["limit_krw"] == 2100


def test_prep_cost_has_no_limit_and_unknown_search_is_refused(led):
    cid = led.reserve(None, "zones", M, 200_000, 10_000)
    led.settle(cid, usage(inp=5_000, out=500))
    with pytest.raises(KeyError):
        led.reserve("unknown", "plan", M, 10, 10)


def test_guards(led):
    with pytest.raises(ValueError):
        led.reserve("s1", "plan", M, cost.MAX_INPUT_TOKENS + 1, 10)
    with pytest.raises(KeyError):
        led.reserve("s1", "plan", "gpt-unknown", 10, 10)


def test_gpu_seconds_are_logged(led):
    led.add_gpu("s1", "scan_pose", 90.5, "직원 자리")
    led.add_gpu("s1", "scan_pose", 9.5)
    assert led.summary("s1")["gpu_s"] == 100


def test_parallel_reserves_never_pass_the_limit(led):
    ok, refused = [], []

    def go():
        try:
            ok.append(led.reserve("s1", "judge", M, 8_000, 0))  # 10원씩, 쓸 수 있는 돈은 50원
        except OverBudget:
            refused.append(1)

    threads = [threading.Thread(target=go) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert (len(ok), len(refused)) == (5, 15)


def test_two_processes_share_one_limit(tmp_path):
    path = tmp_path / "cost.sqlite"
    a, b = Ledger(path, PRICES), Ledger(path, PRICES)
    a.open_search("s1", limit_krw=100)
    a.reserve("s1", "judge", M, 32_000, 0)  # 40원
    with pytest.raises(OverBudget):
        b.reserve("s1", "judge", M, 16_000, 0)  # 20원: 합치면 마무리 몫 앞 50원을 넘는다
    a.close()
    b.close()
