"""Failures must be reported, and a delayed job must not lose or duplicate a trading day."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import yaml

if "anthropic" not in sys.modules:
    sys.modules["anthropic"] = MagicMock()

import modules.reporting as rp
import stock_bot as sb

ROOT = Path(__file__).parent.parent


def _telegram(monkeypatch, codes):
    calls = []
    monkeypatch.setattr(rp, "BOT_TOKEN", "t")
    monkeypatch.setattr(rp, "CHAT_ID", "c")
    monkeypatch.setattr(rp.time, "sleep", lambda s: None)

    def post(*a, **k):
        calls.append(k)
        return MagicMock(status_code=codes[min(len(calls), len(codes)) - 1], text="feil")
    monkeypatch.setattr(rp.requests, "post", post)
    return calls


def test_telegram_reports_success_failure_and_not_configured(monkeypatch):
    _telegram(monkeypatch, [200])
    assert rp.send_telegram("hei") is True
    _telegram(monkeypatch, [500])
    assert rp.send_telegram("hei") is False
    monkeypatch.setattr(rp, "BOT_TOKEN", None)
    assert rp.send_telegram("hei") is None


def test_telegram_retries_a_temporary_failure(monkeypatch):
    calls = _telegram(monkeypatch, [500, 200])
    assert rp.send_telegram("hei") is True and len(calls) == 2


def test_crash_in_any_mode_is_reported(monkeypatch):
    sent = []
    monkeypatch.setenv("BOT_MODE", "premarket")
    monkeypatch.setattr(sb, "ensure_dirs", lambda: None)
    monkeypatch.setattr(sb, "send_telegram", sent.append)

    def boom():
        raise ValueError("noe gikk galt")
    monkeypatch.setattr(sb, "run_premarket", boom)
    with pytest.raises(ValueError):
        sb.main()
    assert len(sent) == 1 and "premarket" in sent[0] and "noe gikk galt" in sent[0]


def test_ai_failure_is_reported(monkeypatch):
    sent = []
    monkeypatch.setattr(sb, "send_telegram", sent.append)
    bad = {f"T{i}": {"source": "fallback", "error": "credit balance too low"} for i in range(6)}
    ok = {f"U{i}": {"source": "claude"} for i in range(4)}
    assert sb.report_ai_failure({**bad, **ok}) == {"requested": 10, "failed": 6}
    assert len(sent) == 1 and "6 av 10" in sent[0] and "credit balance" in sent[0]
    sent.clear()
    sb.report_ai_failure({**ok, "T": {"source": "fallback"}})
    assert sent == []


@pytest.mark.parametrize("now,expected", [
    ("2026-12-15T15:00:00Z", "2026-12-15"),   # normal run after the open
    ("2026-12-15T11:38:58Z", "2026-12-14"),   # late: next morning before the open
    ("2026-12-16T07:08:29Z", "2026-12-15"),
    ("2026-12-16T22:18:58Z", "2026-12-16"),
    ("2026-12-19T03:00:00Z", "2026-12-18"),
    ("2026-12-19T15:00:00Z", "2026-12-18"),   # Saturday
])
def test_delayed_execute_belongs_to_the_session_it_missed(now, expected):
    assert sb.session_to_execute(pd.Timestamp(now)) == expected


def test_performance_row_is_replaced_not_duplicated():
    old = pd.DataFrame([{"date": "2026-10-13", "strategy": "S", "portfolio_value": 1.0},
                        {"date": "2026-10-13", "strategy": "S", "portfolio_value": 2.0},
                        {"date": "2026-12-16", "strategy": "S", "portfolio_value": 3.0},
                        {"date": "2026-12-16", "strategy": "R", "portfolio_value": 4.0}])
    out = sb.upsert_performance(old, {"date": "2026-12-16", "strategy": "S", "portfolio_value": 5.0})
    now = out[(out["date"] == "2026-12-16") & (out["strategy"] == "S")]
    assert list(now["portfolio_value"]) == [5.0]
    assert len(out) == 4 and len(out[out["date"] == "2026-10-13"]) == 2  # history untouched


def test_finished_session_is_not_run_again_the_day_after(monkeypatch):
    perf = pd.DataFrame([{"date": "2026-12-14", "strategy": s} for s in sb.STRATEGIES])
    assert sb.already_executed(perf, "2026-12-14")
    assert not sb.already_executed(perf.iloc[1:], "2026-12-14")
    assert not sb.already_executed(perf, "2026-12-15")


def test_backup_signal_run_is_skipped_when_the_signal_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "SIGNALS_DIR", str(tmp_path))
    monkeypatch.setattr(sb, "last_completed_session", lambda: "2026-12-14")
    assert sb.signal_needed()
    f = tmp_path / "2026-12-14_signal.json"
    f.write_text(json.dumps({"publication_status": "draft"}))
    assert sb.signal_needed()
    f.write_text(json.dumps({"publication_status": "published"}))
    monkeypatch.setattr(sb, "get_signal_publication", lambda r: {"finalized_commit_sha": "abc"})
    assert not sb.signal_needed()


def test_workflows_can_send_alerts_and_have_backup_runs():
    for name in ("signal.yml", "premarket.yml", "execute.yml"):
        wf = yaml.safe_load((ROOT / ".github/workflows" / name).read_text())
        env = next(iter(wf["jobs"].values()))["env"]
        assert {"TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"} <= set(env), name
    wf = yaml.safe_load((ROOT / ".github/workflows/signal.yml").read_text())
    assert len(wf[True]["schedule"]) >= 2
    steps = wf["jobs"]["signal"]["steps"]
    i = next(i for i, s in enumerate(steps) if s.get("id") == "check")
    for s in steps[i + 1:]:
        assert "steps.check.outputs.needed" in s.get("if", "") or "steps.draft.outputs.made" in s.get("if", "") or "always()" in s.get("if", ""), s["name"]


def test_shadow_report_is_not_marked_sent_when_nothing_was_sent():
    src = (ROOT / "v2b_daily_report.py").read_text()
    assert "send_telegram_fn=send_or_raise" in src


def test_signal_made_after_the_open_cannot_trade_at_the_opening_price():
    assert sb.signal_made_after_open({"created_at_utc": "2026-12-15T15:14:59+00:00"}, "2026-12-15")
    assert not sb.signal_made_after_open({"created_at_utc": "2026-12-15T09:14:59+00:00"}, "2026-12-15")


def test_calendar_failure_stops_the_run(monkeypatch):
    sent = []
    monkeypatch.setattr(sb, "send_telegram", sent.append)
    monkeypatch.setattr(sb, "load_latest_signal", lambda: ({}, "x"))

    def down(*a, **k):
        raise sb.CalendarUnavailableError("nede")
    monkeypatch.setattr(sb, "session_to_execute", down)
    with pytest.raises(sb.CalendarUnavailableError):
        sb.run_execute()
    assert len(sent) == 1
