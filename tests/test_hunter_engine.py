"""Portfolio rules for jegerboten."""

import pytest

from hunter import engine as e

BRAKE = {"drawdown": 0.40, "pause_days": 183, "halt_drawdown": 0.50}


def bar(o, c=None, split=0, dividend=0):
    return {"open": o, "close": c or o, "split": split, "dividend": dividend}


def portfolio(kind="hunter", **kw):
    return e.new_portfolio("p", kind, 10000, 20, 0.0025, 0.35, 0.25, **kw)


def cand(t, group="A", price=10.0):
    return {"ticker": t, "group": group, "price": price, "reason": "r", "info": {}}


def bought(p, prices, session="2027-01-05"):
    e.plan_buys(p, [cand(t, group=t, price=v) for t, v in prices.items()], "2027-01-04T22:00", 4, 20)
    e.open_session(p, session, "2027-01-05T14:30", {t: bar(v) for t, v in prices.items()})
    return p


def close(p, bars, session="2027-01-06", **kw):
    return e.close_session(p, session, session + "T22:00", bars, BRAKE, **kw)


def test_buys_five_percent_with_cost():
    p = bought(portfolio(), {"X": 10.0})
    assert p["positions"]["X"]["shares"] == pytest.approx(50)
    assert p["cash"] == pytest.approx(10000 - 500 * 1.0025)


def test_order_never_fills_in_a_session_that_opened_before_the_decision():
    p = portfolio()
    e.plan_buys(p, [cand("X")], "2027-01-05T18:00", 4, 20)
    assert e.open_session(p, "2027-01-05", "2027-01-05T14:30", {"X": bar(10)}) == []
    assert p["orders"] and not p["positions"]
    e.open_session(p, "2027-01-06", "2027-01-06T14:30", {"X": bar(10)})
    assert "X" in p["positions"]


def test_sells_the_next_opening_after_a_fall_of_35_percent_from_the_highest_close():
    p = bought(portfolio(), {"X": 10.0})
    for i, v in enumerate((12, 15, 18, 20)):
        close(p, {"X": bar(v)}, f"2027-01-{6 + i:02d}")
    close(p, {"X": bar(15)}, "2027-01-11")
    assert not p["orders"]
    close(p, {"X": bar(12.9)}, "2027-01-12")
    assert [o["side"] for o in p["orders"]] == ["SELL"]
    e.open_session(p, "2027-01-13", "2027-01-13T14:30", {"X": bar(12.5)})
    assert not p["positions"]
    assert p["cash"] == pytest.approx(10000 - 501.25 + 50 * 12.5 * 0.9975)


def test_recorded_split_changes_nothing_in_value_and_sells_nothing():
    p = bought(portfolio(), {"X": 10.0})
    e.open_session(p, "2027-01-06", "2027-01-06T14:30", {"X": bar(1.0, split=10)})
    assert close(p, {"X": bar(1.0, split=10)}) == [] and not p["orders"]
    assert p["value"] == pytest.approx(10000 - 1.25)


def test_unrecorded_split_waits_a_day_and_is_dropped_when_the_price_returns():
    p = bought(portfolio(), {"X": 10.0})
    assert close(p, {"X": bar(5.0)})[0][0] == "jump"
    assert not p["orders"] and p["value"] == pytest.approx(9998.75)
    close(p, {"X": bar(10.0)}, "2027-01-07")
    assert not p["orders"]


def test_real_crash_sells_after_the_extra_day():
    p = bought(portfolio(), {"X": 10.0})
    close(p, {"X": bar(5.0)})
    close(p, {"X": bar(5.0)}, "2027-01-07")
    assert p["orders"][0]["side"] == "SELL"
    e.open_session(p, "2027-01-08", "2027-01-08T14:30", {"X": bar(4.9)})
    assert not p["positions"]


def test_missing_price_keeps_the_stock():
    p = bought(portfolio(), {"X": 10.0})
    assert close(p, {}) == [("no_price", "X", 1)]
    assert p["value"] == pytest.approx(9998.75) and not p["orders"]


def test_dividend_is_paid_in_cash_and_reinvested_in_the_index():
    p = bought(portfolio(), {"X": 10.0})
    cash = p["cash"]
    e.open_session(p, "2027-01-06", "2027-01-06T14:30", {"X": bar(10, dividend=0.5)})
    assert p["cash"] == pytest.approx(cash + 25)
    i = e.new_portfolio("SPY", "index", 10000, 1, 0.0)
    i["orders"] = [{"side": "BUY", "key": "SPY", "ticker": "SPY", "decided_at": "a", "reason": "", "ref_price": None}]
    e.open_session(i, "2027-01-05", "b", {"SPY": bar(100)})
    e.open_session(i, "2027-01-06", "b", {"SPY": bar(100, dividend=1)})
    assert i["positions"]["SPY"]["shares"] == pytest.approx(101)


def test_winner_is_only_trimmed_down_to_the_cap():
    p = bought(portfolio(), {"X": 10.0, "Y": 10.0})
    x = p["positions"]["X"]
    x["last"] = x["high"] = 100.0
    close(p, {"X": bar(100), "Y": bar(10)})
    assert [o["side"] for o in p["orders"]] == ["TRIM"]
    e.open_session(p, "2027-01-07", "2027-01-07T14:30", {"X": bar(100), "Y": bar(10)})
    assert x["shares"] * 100 / e.value(p) == pytest.approx(0.25, abs=0.001)


def test_sector_limit_and_number_of_stocks():
    p = portfolio()
    made = e.plan_buys(p, [cand(f"A{i}") for i in range(6)] + [cand(f"B{i}", "B") for i in range(6)], "t", 4, 20)
    assert [o["ticker"] for o in made] == ["A0", "A1", "A2", "A3", "B0", "B1", "B2", "B3"]
    p = portfolio()
    assert len(e.plan_buys(p, [cand(f"X{i}", str(i)) for i in range(40)], "t", 4, 50)) == 20
    assert e.plan_buys(p, [cand("NEW", "new")], "t", 4, 5) == []


def test_brake_pauses_purchases_for_six_months_and_then_buys_again():
    p = portfolio()
    e._update_brake(p, "2027-01-05", 5900.0, BRAKE)
    assert not e.can_buy(p) and p["paused_until"] == "2027-07-07"
    e._update_brake(p, "2027-07-07", 5950.0, BRAKE)
    assert e.can_buy(p)


def test_fifty_percent_fall_stops_the_bot_but_not_a_draw():
    for kind, stopped in (("hunter", True), ("lottery", False)):
        p = portfolio(kind)
        e._update_brake(p, "2027-01-05", 4900.0, BRAKE)
        e._update_brake(p, "2027-09-01", 4950.0, BRAKE)
        assert e.can_buy(p) != stopped


def test_two_bad_quarters_sell():
    p = bought(portfolio(), {"X": 10.0})
    close(p, {"X": bar(10)}, bad_accounts=["X"])
    assert "kvartaler" in p["orders"][0]["reason"]


def test_scout_sells_after_a_year_only_when_behind_the_index():
    for index_now, sold in ((130, True), (105, False)):
        p = portfolio(max_days=365)
        e.plan_buys(p, [cand("X")], "a", 4, 1)
        e.open_session(p, "2027-01-05", "b", {"X": bar(10)}, spy_open=100)
        close(p, {"X": bar(11)}, "2028-01-04", spy_close=index_now)
        assert not p["orders"]
        close(p, {"X": bar(11)}, "2028-01-05", spy_close=index_now)
        assert bool(p["orders"]) == sold


def test_buy_is_dropped_when_the_price_has_jumped():
    p = portfolio()
    e.plan_buys(p, [cand("X")], "a", 4, 1)
    assert e.open_session(p, "s", "b", {"X": bar(20)})[0]["action"] == "SKIPPED"
    assert not p["positions"] and p["cash"] == 10000


def test_last_purchases_share_the_cash_that_is_left():
    p = portfolio()
    p["cash"] = 800.0
    p["positions"]["OLD"] = {"ticker": "OLD", "shares": 920.0, "entry": 10, "last": 10.0, "high": 10, "missing": 0}
    e.plan_buys(p, [cand("X"), cand("Y", "B")], "a", 4, 2)
    e.open_session(p, "2027-01-06", "b", {"OLD": bar(10), "X": bar(10), "Y": bar(10)})
    assert p["positions"]["X"]["shares"] == pytest.approx(p["positions"]["Y"]["shares"]) and 0 <= p["cash"] < 0.01
