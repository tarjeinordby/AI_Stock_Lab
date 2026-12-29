"""Signals must be built on final prices from the session they claim to describe."""

import sys
from unittest.mock import MagicMock

import pandas as pd
import pytest

if "anthropic" not in sys.modules:
    sys.modules["anthropic"] = MagicMock()

import modules.market_data as md


def _df(last_date, n=300, last_close=100.0):
    idx = pd.bdate_range(end=last_date, periods=n)
    close = [100.0] * (n - 1) + [last_close]
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close,
                         "Volume": [1e6] * n}, index=idx)


def test_unfinished_bar_after_the_signal_session_is_removed():
    data = {"SPY": _df("2026-12-15"), "QQQ": _df("2026-12-15"), "AAPL": _df("2026-12-15", last_close=90.0)}
    kept, report = md.align_to_session(data, "2026-12-14")
    assert kept["AAPL"].index[-1] == pd.Timestamp("2026-12-14")
    assert kept["AAPL"]["Close"].iloc[-1] == 100.0
    assert report["stale_tickers"] == []


def test_ticker_without_the_session_price_is_excluded_and_listed():
    data = {t: _df("2026-12-14") for t in ("SPY", "QQQ", "A", "B", "C", "D", "E", "F", "G", "H", "I")}
    data["OLD"] = _df("2026-12-11")
    kept, report = md.align_to_session(data, "2026-12-14")
    assert "OLD" not in kept and report["stale_tickers"] == ["OLD"]


def test_missing_benchmark_or_widespread_gap_stops_the_signal():
    ok = {t: _df("2026-12-14") for t in ("QQQ", "A", "B")}
    with pytest.raises(md.StalePriceDataError):
        md.align_to_session({**ok, "SPY": _df("2026-12-11")}, "2026-12-14")
    many_old = {"SPY": _df("2026-12-14"), "QQQ": _df("2026-12-14")}
    many_old.update({f"T{i}": _df("2026-12-11") for i in range(8)})
    with pytest.raises(md.StalePriceDataError):
        md.align_to_session(many_old, "2026-12-14")


def test_empty_download_stops_the_signal():
    with pytest.raises(md.StalePriceDataError):
        md.align_to_session({}, "2026-12-14")


def test_tickers_missing_from_a_partial_download_count_as_gaps():
    data = {"SPY": _df("2026-12-14"), "QQQ": _df("2026-12-14"), "A": _df("2026-12-14")}
    with pytest.raises(md.StalePriceDataError):
        md.align_to_session(data, "2026-12-14", expected_count=500)


def test_download_retries_until_the_session_price_arrives(monkeypatch):
    answers = [{"SPY": _df("2026-12-11"), "QQQ": _df("2026-12-11")},
               {"SPY": _df("2026-12-14"), "QQQ": _df("2026-12-14")}]
    waits = []
    monkeypatch.setattr(md, "download_daily_data", lambda t: answers.pop(0))
    kept, _ = md.download_session_data(["SPY", "QQQ"], "2026-12-14", attempts=3, sleep_fn=waits.append)
    assert kept["SPY"].index[-1] == pd.Timestamp("2026-12-14") and len(waits) == 1


def test_download_gives_up_with_an_error(monkeypatch):
    monkeypatch.setattr(md, "download_daily_data", lambda t: {"SPY": _df("2026-12-11")})
    with pytest.raises(md.StalePriceDataError):
        md.download_session_data(["SPY"], "2026-12-14", attempts=2, sleep_fn=lambda s: None)


def test_waits_until_closing_prices_are_final():
    close = pd.Timestamp("2026-12-14T21:00:00Z")
    assert md.seconds_until_final(close, close + pd.Timedelta(minutes=5)) == 15 * 60
    assert md.seconds_until_final(close, close + pd.Timedelta(hours=3)) == 0


def test_signal_stops_with_alert_and_writes_nothing_on_stale_prices(monkeypatch):
    import stock_bot as sb
    sent, saved = [], []
    monkeypatch.setattr(sb, "last_completed_session", lambda: "2026-12-14")
    monkeypatch.setattr(sb, "build_universe", lambda: ["SPY"])
    monkeypatch.setattr(sb, "send_telegram", sent.append)
    monkeypatch.setattr(sb, "save_json", lambda *a: saved.append(a))

    def stale(*a, **k):
        raise md.StalePriceDataError("SPY mangler kurs")
    monkeypatch.setattr(sb, "download_session_data", stale)
    with pytest.raises(md.StalePriceDataError):
        sb.run_signal()
    assert len(sent) == 1 and "2026-12-14" in sent[0] and saved == []
