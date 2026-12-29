"""Findings from the independent review of the data fixes."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import yaml

if "anthropic" not in sys.modules:
    sys.modules["anthropic"] = MagicMock()

import modules.corporate_actions as ca
import modules.market_data as md
import modules.state as st
import stock_bot as sb

ROOT = Path(__file__).parent.parent
DAY1, DAY2, DAY3 = "2026-12-15", "2026-12-16", "2026-12-17"


def _states(last=100.0, **pos):
    return {"S": {"created_at": "c", "cash": 1000.0, "positions": {"X": {
        "shares": 3.0, "avg_price": 100.0, "last_price": last, "highest_price": 100.0,
        "buy_date": "2026-12-01", **pos}}}}


def _hold(states, price, day, unchecked=()):
    ex, val = {"X": price}, {"X": price}
    return ca.hold_unexplained_moves(states, ex, val, day, unchecked), ex, val


# --- 1: splits that were not recorded or could not be checked ---

def test_unrecorded_three_for_two_split_is_paused():
    paused, ex, val = _hold(_states(), 66.7, DAY1)
    assert paused == ["X"] and "X" not in ex and val["X"] == 100.0


def test_unchecked_stock_stays_paused_until_it_can_be_checked():
    states = _states()
    assert _hold(states, 80.0, DAY1, {"X"})[0] == ["X"]
    assert _hold(states, 80.0, DAY2, {"X"})[0] == ["X"]
    assert _hold(states, 80.0, DAY3)[0] == []          # checked, no split: a real fall


def test_unchecked_stock_with_a_normal_move_trades_as_usual():
    assert _hold(_states(), 95.0, DAY1, {"X"})[0] == []


def test_dividend_found_after_a_later_split_was_applied_is_not_multiplied():
    state = _states()["S"]
    split = {"date": DAY2, "split": 10.0, "dividend": 0.0}
    state, tr = ca.apply_to_strategy(state, pd.DataFrame(), "S", {"X": [split]}, [], DAY2)
    late = {"date": DAY1, "split": 0.0, "dividend": 0.2}   # 2.0 per old share
    state, tr = ca.apply_to_strategy(state, tr, "S", {"X": [late, split]}, [], DAY3)
    assert state["cash"] == pytest.approx(1006.0)


# --- 2: a failed check of splits and dividends does not cancel the day ---

def _raw():
    return pd.concat({"X": pd.DataFrame({"Close": [1.0], "Dividends": [0.0], "Stock Splits": [0.0]},
                                        index=pd.to_datetime([DAY1]))}, axis=1)


def test_fetch_retries(monkeypatch):
    answers, waits = [pd.DataFrame(), _raw()], []
    monkeypatch.setattr(ca.yf, "download", lambda **k: answers.pop(0))
    events, _ = ca.fetch_corporate_actions({"X": DAY1}, DAY1, sleep_fn=waits.append)
    assert events == {"X": []} and len(waits) == 1


@pytest.mark.parametrize("answer", [ca.CorporateActionDataError("nede"), ({"SPY": []}, ["X"])])
def test_failed_check_returns_the_unchecked_stocks_and_goes_on(monkeypatch, answer):
    sent, strat = [], next(iter(sb.STRATEGIES))
    empty = {"created_at": "c", "cash": 1.0, "positions": {}}
    monkeypatch.setattr(sb, "load_strategy_state",
                        lambda n: _states()["S"] if n == strat else json.loads(json.dumps(empty)))
    monkeypatch.setattr(sb, "save_strategy_state", lambda *a: None)
    monkeypatch.setattr(sb, "load_benchmark_state", lambda: {})
    monkeypatch.setattr(sb, "save_benchmark_state", lambda s: None)
    monkeypatch.setattr(sb, "load_orders", lambda: {})
    monkeypatch.setattr(sb, "send_telegram", sent.append)

    def fetch(*a, **k):
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(sb, "fetch_corporate_actions", fetch)
    _, unchecked = sb.apply_corporate_actions(pd.DataFrame(), DAY1)
    assert "X" in unchecked and len(sent) == 1


def test_execute_has_a_backup_run():
    wf = yaml.safe_load((ROOT / ".github/workflows/execute.yml").read_text())
    assert len(wf[True]["schedule"]) == 2


def test_backup_execute_does_nothing_when_the_day_is_done(monkeypatch):
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    today = sb.now_ny().strftime("%Y-%m-%d")
    monkeypatch.setattr(sb, "session_to_execute", lambda: today)
    monkeypatch.setattr(sb, "load_latest_signal", lambda: ({}, "x"))
    monkeypatch.setattr(sb, "load_performance",
                        lambda: pd.DataFrame([{"date": today, "strategy": s} for s in sb.STRATEGIES]))
    monkeypatch.setattr(sb, "load_trades", lambda: pytest.fail("skulle ikke kjørt"))
    sb.run_execute()


# --- 3: alerts ---

def test_no_opening_prices_is_retried_then_an_error(monkeypatch):
    answers = [{}, {"SPY": 1.0}]
    monkeypatch.setattr(md, "prefetch_execution_prices", lambda t, d: answers.pop(0))
    assert md.fetch_opening_prices(["SPY"], DAY1, sleep_fn=lambda s: None) == {"SPY": 1.0}
    monkeypatch.setattr(md, "prefetch_execution_prices", lambda t, d: {})
    with pytest.raises(md.StalePriceDataError):
        md.fetch_opening_prices(["SPY"], DAY1, sleep_fn=lambda s: None)


def _stale_signal(monkeypatch, sent):
    def stale(*a, **k):
        raise md.StalePriceDataError("mangler")
    monkeypatch.setattr(sb, "last_completed_session", lambda: "2026-12-14")
    monkeypatch.setattr(sb, "build_universe", lambda: ["SPY"])
    monkeypatch.setattr(sb, "send_telegram", sent.append)
    monkeypatch.setattr(sb, "download_session_data", stale)


def test_early_signal_attempt_waits_quietly_for_the_backup(monkeypatch, tmp_path):
    sent, out = [], tmp_path / "out"
    _stale_signal(monkeypatch, sent)
    monkeypatch.setenv("SIGNAL_LAST_ATTEMPT", "false")
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("BOT_MODE", "signal")
    monkeypatch.setattr(sb, "ensure_dirs", lambda: None)
    sb.main()
    assert sent == [] and out.read_text().strip() == "made=false"


def test_last_signal_attempt_fails_loudly(monkeypatch):
    sent = []
    _stale_signal(monkeypatch, sent)
    monkeypatch.setenv("SIGNAL_LAST_ATTEMPT", "true")
    with pytest.raises(md.StalePriceDataError):
        sb.run_signal()
    assert len(sent) == 1


def test_signal_workflow_publishes_only_when_a_signal_was_made():
    wf = yaml.safe_load((ROOT / ".github/workflows/signal.yml").read_text())
    crons = [s["cron"] for s in wf[True]["schedule"]]
    steps = wf["jobs"]["signal"]["steps"]
    i = next(i for i, s in enumerate(steps) if s.get("id") == "draft")
    last = steps[i]["env"]["SIGNAL_LAST_ATTEMPT"]
    assert crons[0] in last and crons[1] in last and crons[2] not in last
    for s in steps[i + 1:]:
        assert "steps.draft.outputs.made" in s["if"] or "always()" in s["if"], s["name"]


# --- smaller findings ---

def test_published_signal_without_confirmation_is_made_again(monkeypatch, tmp_path):
    monkeypatch.setattr(sb, "SIGNALS_DIR", str(tmp_path))
    monkeypatch.setattr(sb, "last_completed_session", lambda: "2026-12-14")
    (tmp_path / "2026-12-14_signal.json").write_text(
        json.dumps({"publication_status": "published", "signal_run_id": "r"}))
    monkeypatch.setattr(sb, "get_signal_publication", lambda r: {"finalized_commit_sha": ""})
    assert sb.signal_needed()
    monkeypatch.setattr(sb, "get_signal_publication", lambda r: {"finalized_commit_sha": "abc"})
    assert not sb.signal_needed()


def test_missing_benchmark_file_with_history_stops(monkeypatch, tmp_path):
    monkeypatch.setattr(st, "BENCHMARK_FILE", str(tmp_path / "b.json"))
    monkeypatch.setattr(st, "PERFORMANCE_FILE", str(tmp_path / "p.csv"))
    assert st.load_benchmark_state()["SPY"] == {}
    (tmp_path / "p.csv").write_text("date,strategy\n2026-12-01,S\n")
    with pytest.raises(RuntimeError, match="mangler"):
        st.load_benchmark_state()


def test_held_stock_without_analysis_is_listed():
    states = {"S": _states()["S"]}
    assert ca.find_positions_without_analysis(states, {"S": {"candidates": [{"ticker": "Y"}]}}) == ["X"]
    assert ca.find_positions_without_analysis(states, {"S": {"candidates": [{"ticker": "X"}]}}) == []


# --- second review ---

def test_remade_signal_with_the_same_run_id_gets_its_own_publication(monkeypatch, tmp_path):
    import modules.publication as pub
    monkeypatch.setattr(pub, "PUBLICATIONS_FILE", tmp_path / "p.jsonl")
    monkeypatch.setattr(pub, "_LOCK_FILE", tmp_path / "p.lock")

    pub.write_signal_publication("r", "s.json", "sha1", "T1")
    pub.write_signal_publication("r", "s.json", "sha1", "T1")            # plain retry: no new record
    assert len((tmp_path / "p.jsonl").read_text().splitlines()) == 1

    pub.write_signal_publication("r", "s.json", "sha2", "T2")            # remade, never confirmed
    rec = pub.get_signal_publication("r")
    assert (rec["commit_sha"], rec["published_at"]) == ("sha2", "T2")
    assert not rec.get("finalized_commit_sha")
    pub.write_publication_ack("r", "final2")
    pub.write_publication_ack("r", "other")                              # plain retry: no new record
    assert pub.get_signal_publication("r")["finalized_commit_sha"] == "final2"

    pub.write_signal_publication("r", "s.json", "sha3", "T3")            # an old confirmation
    assert not pub.get_signal_publication("r").get("finalized_commit_sha")  # does not cover a new version
    pub.write_publication_ack("r", "final3")
    assert pub.get_signal_publication("r")["finalized_commit_sha"] == "final3"


@pytest.mark.parametrize("name", ["signal.yml", "execute.yml"])
def test_backup_job_uses_the_newest_commit_not_the_one_it_was_queued_with(name):
    wf = yaml.safe_load((ROOT / ".github/workflows" / name).read_text())
    checkout = next(s for s in next(iter(wf["jobs"].values()))["steps"] if "checkout" in s.get("uses", ""))
    assert checkout["with"]["ref"] == "${{ github.ref_name }}"
