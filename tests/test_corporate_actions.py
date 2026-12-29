"""Splits, dividends and takeovers must change a position exactly once and correctly."""

import copy
import sys
from unittest.mock import MagicMock

import pandas as pd
import pytest

if "anthropic" not in sys.modules:
    sys.modules["anthropic"] = MagicMock()

import modules.corporate_actions as ca
from modules.reconcile import reconcile_strategy


def _state(ticker="NVDA", shares=3.0, avg=900.0, last=950.0, buy="2026-12-01", cash=1000.0):
    return {"created_at": "2026-10-13T00:00:00+00:00", "cash": cash, "cooldowns": {},
            "positions": {ticker: {"shares": shares, "avg_price": avg, "last_price": last,
                                   "highest_price": 1000.0, "pyramid_min_price": 918.0,
                                   "buy_date": buy}}}


def _apply(state, events, session="2026-12-15", mergers=(), trades=None):
    trades = pd.DataFrame() if trades is None else trades
    return ca.apply_to_strategy(state, trades, "S", events, list(mergers), session)


def test_split_changes_shares_and_every_price_field():
    st, tr = _apply(_state(), {"NVDA": [{"date": "2026-12-15", "split": 10.0, "dividend": 0.0}]})
    p = st["positions"]["NVDA"]
    assert (p["shares"], p["avg_price"], p["last_price"]) == (30.0, 90.0, 95.0)
    assert (p["highest_price"], p["pyramid_min_price"]) == (100.0, 91.8)
    assert list(tr["action"]) == ["SPLIT"] and tr.iloc[0]["shares"] == 27.0


def test_same_split_is_never_applied_twice_even_on_a_later_day():
    ev = {"NVDA": [{"date": "2026-12-15", "split": 10.0, "dividend": 0.0}]}
    st, tr = _apply(_state(), ev)
    st, tr = _apply(st, ev, session="2026-12-16", trades=tr)
    assert st["positions"]["NVDA"]["shares"] == 30.0 and len(tr) == 1


def test_reverse_split():
    st, _ = _apply(_state(shares=100.0, avg=5.0), {"NVDA": [{"date": "2026-12-15", "split": 0.1, "dividend": 0.0}]})
    assert st["positions"]["NVDA"]["shares"] == pytest.approx(10.0)
    assert st["positions"]["NVDA"]["avg_price"] == pytest.approx(50.0)


def test_events_on_or_before_the_purchase_day_and_future_events_are_ignored():
    ev = {"NVDA": [{"date": d, "split": 2.0, "dividend": 1.0} for d in ("2026-11-30", "2026-12-01", "2026-12-16")]}
    st, tr = _apply(_state(), ev)
    assert st["positions"]["NVDA"]["shares"] == 3.0 and st["cash"] == 1000.0 and tr.empty


def test_dividend_is_paid_once_in_cash():
    ev = {"NVDA": [{"date": "2026-12-10", "split": 0.0, "dividend": 2.0}]}
    st, tr = _apply(_state(), ev)
    st, tr = _apply(st, ev, trades=tr, session="2026-12-16")
    assert st["cash"] == 1006.0 and list(tr["action"]) == ["DIVIDEND"]


def test_dividend_before_a_split_uses_the_original_amount_per_share():
    # The source divides old dividends by later splits: 2.0 per old share is shown as 0.2.
    ev = {"NVDA": [{"date": "2026-12-10", "split": 0.0, "dividend": 0.2},
                   {"date": "2026-12-15", "split": 10.0, "dividend": 0.0}]}
    st, _ = _apply(_state(), ev)
    assert st["cash"] == pytest.approx(1006.0) and st["positions"]["NVDA"]["shares"] == 30.0


def test_takeover_pays_cash_plus_share_value_and_closes_the_position():
    deal = {"ticker": "ROKU", "effective_date": "2026-11-06", "cash_per_share": 95.30,
            "stock_ticker": "FOXA", "stock_ratio": 0.9799, "stock_price": 66.64}
    st, tr = _apply(_state("ROKU", 4.0, 120.0, 160.52, "2026-10-14"), {}, mergers=[deal])
    assert "ROKU" not in st["positions"]
    assert st["cash"] == pytest.approx(1000 + 4 * (95.30 + 0.9799 * 66.64), abs=0.01)
    assert list(tr["action"]) == ["MERGER"]
    st2, tr2 = _apply(copy.deepcopy(st), {}, mergers=[deal], trades=tr)
    assert st2["cash"] == st["cash"] and len(tr2) == 1


def test_lost_log_row_is_restored_after_a_crash_without_paying_again():
    ev = {"NVDA": [{"date": "2026-12-10", "split": 0.0, "dividend": 2.0}]}
    st, _ = _apply(_state(), ev)                     # state saved, trades.csv never written
    st, tr = _apply(st, ev, trades=pd.DataFrame())
    assert st["cash"] == 1006.0 and len(tr) == 1


def test_reconciliation_understands_all_three_events():
    buy = {"timestamp_utc": "2026-10-14T15:00:00+00:00", "strategy": "S", "action": "BUY",
           "ticker": "ROKU", "shares": 4.0, "price": 100.0, "value": 400.0, "cost": 0.0}
    st = _state("ROKU", 4.0, 100.0, 100.0, "2026-10-14", cash=9600.0)
    ev = {"ROKU": [{"date": "2026-10-20", "split": 2.0, "dividend": 0.0},
                   {"date": "2026-10-25", "split": 0.0, "dividend": 1.0}]}
    deal = {"ticker": "ROKU", "effective_date": "2026-11-06", "cash_per_share": 60.0}
    st, tr = _apply(st, ev, mergers=[deal], trades=pd.DataFrame([buy]))
    assert st["cash"] == pytest.approx(9600 + 8 + 480)
    assert reconcile_strategy(tr, st, "S")["ok"]


def test_unexplained_halving_is_held_one_day_then_accepted():
    states = {"S": _state(last=100.0)}
    prices, valuation = {"NVDA": 50.0}, {"NVDA": 50.0}
    held = ca.hold_unexplained_moves(states, prices, valuation, "2026-12-15")
    assert held == ["NVDA"] and "NVDA" not in prices and valuation["NVDA"] == 100.0
    prices, valuation = {"NVDA": 50.0}, {"NVDA": 50.0}
    assert ca.hold_unexplained_moves(states, prices, valuation, "2026-12-15") == ["NVDA"]
    prices, valuation = {"NVDA": 50.0}, {"NVDA": 50.0}
    assert ca.hold_unexplained_moves(states, prices, valuation, "2026-12-16") == []
    assert prices["NVDA"] == 50.0


def test_ordinary_fall_is_not_held():
    states = {"S": _state(last=100.0)}
    prices = {"NVDA": 75.0}
    assert ca.hold_unexplained_moves(states, prices, dict(prices), "2026-12-15") == []
    assert prices["NVDA"] == 75.0


def test_held_stocks_without_fresh_price_are_listed():
    states = {"S": _state("ROKU"), "T": _state("NVDA")}
    assert ca.find_positions_without_price(states, {"NVDA": 1.0}) == ["ROKU"]


def test_source_failure_stops_instead_of_missing_a_split(monkeypatch):
    def boom(*a, **k):
        raise OSError("nede")
    monkeypatch.setattr(ca.yf, "download", boom)
    with pytest.raises(ca.CorporateActionDataError):
        ca.fetch_corporate_actions({"NVDA": "2026-12-01"}, "2026-12-15", sleep_fn=lambda s: None)


def test_fetch_reads_recorded_splits_and_dividends(monkeypatch):
    idx = pd.to_datetime(["2026-12-10", "2026-12-15"])
    raw = pd.concat({"NVDA": pd.DataFrame({"Close": [1.0, 1.0], "Dividends": [0.2, 0.0],
                                           "Stock Splits": [0.0, 10.0]}, index=idx)}, axis=1)
    monkeypatch.setattr(ca.yf, "download", lambda **k: raw)
    ev, missing = ca.fetch_corporate_actions({"NVDA": "2026-12-01", "ROKU": "2026-10-14"}, "2026-12-15")
    assert ev["NVDA"] == [{"date": "2026-12-10", "split": 0.0, "dividend": 0.2},
                          {"date": "2026-12-15", "split": 10.0, "dividend": 0.0}]
    assert missing == ["ROKU"]


def test_benchmark_return_includes_its_own_dividends_and_splits():
    import stock_bot as sb
    b = {"SPY": {"start_price": 100.0, "last_price": 110.0, "start_date": "2026-10-13",
                 "events": [{"date": "2026-12-18", "split": 0.0, "dividend": 2.0}]},
         "QQQ": {"start_price": 100.0, "last_price": 55.0, "start_date": "2026-10-13",
                 "events": [{"date": "2026-12-18", "split": 2.0, "dividend": 0.0}]}}
    assert sb.benchmark_return(b, "SPY") == pytest.approx(0.12)
    assert sb.benchmark_return(b, "QQQ") == pytest.approx(0.10)
