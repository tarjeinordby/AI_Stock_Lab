"""Whole runs of jegerboten over many sessions, with invented prices and no network."""

import copy
import json
from collections import Counter

import pandas as pd
import pytest

from hunter import ai, bot, common, prices, sec, universe, xapi
from modules.exchange_calendar import session_close_utc, session_open_utc

SECTORS = ["Energy", "Industrials", "Materials", "Utilities", "Health Care", "Consumer Staples", "Information Technology"]
TICKERS = [f"T{i:02d}" for i in range(50)]


class World:
    """Prices for every stock, and a clock that follows the sessions."""

    def __init__(self):
        self.days = pd.bdate_range("2026-12-28", "2027-07-30")
        self.days = [d for d in self.days if bot.last_completed_session(d + pd.Timedelta(hours=23)) == str(d.date())]
        idx = pd.DatetimeIndex(self.days)
        self.frames = {t: pd.DataFrame({"open": 10.0, "close": 10.0, "volume": 1e6, "dividend": 0.0, "split": 0.0,
                                        "later_splits": 1.0}, index=idx)
                       for t in TICKERS + ["SPY", "IJR", "NEW"] + list(prices.SECTOR_ETF.values())}
        self.session, self.sent, self.now = None, [], None

    def at(self, day, hours_after_close=1):
        self.session = day
        self.now = session_close_utc(day) + pd.Timedelta(hours=hours_after_close)


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = World()
    w.dir = tmp_path
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(common, "alert", w.sent.append)
    monkeypatch.setattr(common, "utc_now", lambda: w.now.to_pydatetime())
    monkeypatch.setattr(bot, "last_completed_session", lambda: w.session)
    cut = lambda ts: {t: w.frames[t][:w.session] for t in ts if t in w.frames}   # noqa: E731
    monkeypatch.setattr(prices, "fetch_ready", lambda ts, *a, **k: cut(ts))
    monkeypatch.setattr(prices, "download", lambda ts, *a: cut(ts))
    monkeypatch.setattr(universe, "base_list", lambda i: (
        {t: {"name": t, "sector": SECTORS[n % 7], "index": 600, "cik": n + 1} for n, t in enumerate(TICKERS)}, []))
    monkeypatch.setattr(sec, "cik_map", lambda: {"NEW": 99})

    def examine(companies, session, rules, min_share=0.8):
        return {t: {"ticker": t, "name": c["name"], "sector": c["sector"], "cik": c["cik"], "fails": [], "market_cap": 1e9,
                    "month_rise": 0.0, "daily_value": 9e6, "figures": {},
                    "price": float(w.frames[t]["close"][:session].iloc[-1])} for t, c in companies.items() if t in w.frames}
    monkeypatch.setattr(universe, "examine", examine)
    monkeypatch.setattr(sec, "company_facts", lambda c: {})
    monkeypatch.setattr(sec, "key_figures", lambda f, s: {"two_bad_quarters": False})
    monkeypatch.setattr(sec, "submissions", lambda c: None)
    monkeypatch.setattr(sec, "filings", lambda *a, **k: [])
    monkeypatch.setattr(xapi, "ready", lambda: False)
    monkeypatch.setattr(bot, "find_companies", lambda *a: [])
    monkeypatch.setattr(bot, "log_insiders", lambda *a: None)
    monkeypatch.setattr(bot, "score_candidates", lambda cfg, cs: {
        c["ticker"]: {"score": 100 - TICKERS.index(c["ticker"]), "reason": "r"} for c in cs})
    monkeypatch.setattr(ai, "find_themes", lambda m, c: [])
    return w


@pytest.fixture
def cfg():
    c = copy.deepcopy(common.config())
    c.update(enabled=True, ai_enabled=True, lotteries=8)
    return c


def test_reports_are_read_once_and_old_notes_are_used_when_the_money_is_spent(world, cfg, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(common, "DATA", world.dir)
    monkeypatch.setattr(common, "alert", world.sent.append)
    filing, read = {"accessionNumber": "1", "form": "10-Q", "filingDate": "2027-01-01"}, []
    monkeypatch.setattr(sec, "submissions", lambda c: None)
    monkeypatch.setattr(sec, "filings", lambda *a: [dict(filing)])
    monkeypatch.setattr(sec, "report_text", lambda *a: ("x", True))
    monkeypatch.setattr(ai, "read_report", lambda c, *a: read.append(c["ticker"]) or {"summary": "s"})
    monkeypatch.setattr(ai, "score", lambda cs, notes, c: notes)
    cs = [{"ticker": t, "cik": 1} for t in ("A", "B", "C", "D")]
    bot.score_candidates(cfg, cs)
    bot.score_candidates(cfg, cs)
    assert read == ["A", "B", "C", "D"]
    filing["accessionNumber"] = "2"
    common.add_cost("ai", 13.9, "before")
    assert bot.score_candidates(cfg, cs)["A"]["filing"] == "1" and "nyeste rapporten" in world.sent[-1]
    with pytest.raises(ai.AIError):
        bot.score_candidates(cfg, [{"ticker": t, "cik": 1} for t in ("A", "X", "Y")])


def run(w, cfg, start, end):
    for d in (str(x.date()) for x in w.days):
        if start <= d <= end:
            w.at(d)
            bot.run_daily(cfg)
    return common.load("state.json")


def begin(w, cfg):
    w.at("2026-12-31")
    bot.start(cfg)


def trades(**kw):
    return [t for t in common.read_log("trades.jsonl") if all(t[k] == v for k, v in kw.items())]


def test_first_four_weeks_five_purchases_a_week_best_scores_first(world, cfg):
    begin(world, cfg)
    s = run(world, cfg, "2027-01-01", "2027-02-12")
    buys = trades(portfolio="jeger", action="BUY")
    assert Counter(bot.week(t["session"]) for t in buys).most_common(1)[0][1] <= 5 or len(buys) == 20
    assert buys[0]["ticker"] == "T00" and len(buys) == 20
    assert {len(p["positions"]) for n, p in s["portfolios"].items() if n == "jeger" or n.startswith("lodd-")} == {20}
    sectors = Counter(x["group"] for x in s["portfolios"]["jeger"]["positions"].values())
    assert max(sectors.values()) <= 4


def test_every_fill_is_later_than_the_decision(world, cfg):
    begin(world, cfg)
    s = run(world, cfg, "2027-01-01", "2027-01-15")
    orders = [o for p in s["portfolios"].values() for o in p["orders"]]
    for t in trades(action="BUY"):
        assert t["session"] > "2026-12-31"
    for o in orders:
        assert o["decided_at"] > session_open_utc(s["last_session"]).isoformat(timespec="seconds")


def test_running_twice_changes_nothing(world, cfg):
    begin(world, cfg)
    run(world, cfg, "2027-01-01", "2027-01-08")
    before, n, sent = common.load("state.json"), len(trades()), len(world.sent)
    bot.run_daily(cfg)
    assert common.load("state.json") == before and len(trades()) == n and len(world.sent) == sent


def test_missed_days_give_the_same_result_as_daily_runs(world, cfg, tmp_path, monkeypatch):
    world.frames["T00"].loc["2027-02-10":, ["open", "close"]] = 8.0
    begin(world, cfg)
    run(world, cfg, "2027-01-01", "2027-02-05")
    saved = (tmp_path / "state.json").read_text()
    daily = run(world, cfg, "2027-02-08", "2027-02-12")
    (tmp_path / "state.json").write_text(saved)
    world.at("2027-02-12")
    bot.run_daily(cfg)
    late = common.load("state.json")
    value = lambda s: {n: round(p["value"], 6) for n, p in s["portfolios"].items()}   # noqa: E731
    assert value(late) == value(daily)


def test_sold_after_the_fall_and_replaced_the_next_month(world, cfg):
    begin(world, cfg)
    run(world, cfg, "2027-01-01", "2027-02-26")
    f = world.frames["T00"]
    for day, v in zip([d for d in f.index if d >= pd.Timestamp("2027-03-08")], (8.5, 7.4, 6.4)):
        f.loc[day:, ["open", "close"]] = v
    s = run(world, cfg, "2027-03-01", "2027-03-31")
    assert [t["session"] for t in trades(portfolio="jeger", action="SELL", ticker="T00")] == ["2027-03-11"]
    assert len(s["portfolios"]["jeger"]["positions"]) == 19
    s = run(world, cfg, "2027-04-01", "2027-04-05")
    assert len(s["portfolios"]["jeger"]["positions"]) == 20


def test_ai_failure_warns_buys_nothing_and_is_retried(world, cfg, monkeypatch):
    begin(world, cfg)
    good = bot.score_candidates

    def bad(*a):
        raise ai.AIError("credit balance is too low")
    monkeypatch.setattr(bot, "score_candidates", bad)
    world.at("2027-01-04")
    with pytest.raises(SystemExit):
        bot.run_daily(cfg)
    s = common.load("state.json")
    assert s["last_session"] == "2027-01-04" and s["month"] is None and "credit" in world.sent[-1]
    assert not any(p["positions"] for n, p in s["portfolios"].items() if p["kind"] != "index")
    monkeypatch.setattr(bot, "score_candidates", good)
    world.at("2027-01-04", 8)
    bot.run_daily(cfg)
    assert len(common.load("state.json")["portfolios"]["jeger"]["orders"]) == 5


def test_serious_news_postpones_a_candidate(world, cfg):
    begin(world, cfg)
    monthly = bot.monthly_choice

    def with_news(*a):
        monthly(*a)
        common.save("blocked.json", {"T00": "svindelmistanke"})
    bot.monthly_choice = with_news
    try:
        run(world, cfg, "2027-01-01", "2027-01-08")
    finally:
        bot.monthly_choice = monthly
    assert trades(portfolio="jeger", action="BUY")[0]["ticker"] == "T01"


def test_trial_without_ai_draws_lots_for_the_main_bot_too(world, cfg, monkeypatch):
    cfg["ai_enabled"] = False
    monkeypatch.setattr(bot, "score_candidates", lambda *a: pytest.fail("AI skal ikke brukes"))
    monkeypatch.setattr(ai, "find_themes", lambda *a: pytest.fail("AI skal ikke brukes"))
    begin(world, cfg)
    run(world, cfg, "2027-01-01", "2027-01-08")
    assert trades(portfolio="jeger", action="BUY")[0]["reason"] == "loddtrekning"


def test_delisted_stock_is_only_paid_out_with_a_notice(world, cfg, monkeypatch):
    begin(world, cfg)
    run(world, cfg, "2027-01-01", "2027-02-12")
    world.frames["T00"] = world.frames["T00"][:"2027-02-12"]
    s = run(world, cfg, "2027-02-15", "2027-02-26")
    assert "T00" in s["portfolios"]["jeger"]["positions"]
    monkeypatch.setattr(sec, "filings", lambda sub, forms, since=None: [{"form": "25"}] if "25" in forms else [])
    s = run(world, cfg, "2027-03-01", "2027-03-12")
    assert not any("T00" in p["positions"] for p in s["portfolios"].values())
    assert trades(portfolio="jeger", action="SETTLED")[0]["price"] == 10.0


def test_scout_buys_with_a_sector_fund_and_draws(world, cfg, monkeypatch):
    pick = {"ticker": "NEW", "name": "N", "theme": "T", "sector": "Energy", "reason": "r", "sources": ["u"], "wrong_if": "w",
            "problem": None}
    monkeypatch.setattr(ai, "find_themes", lambda m, c: [{"name": "T", "why": "w", "x_query": "q"}])
    monkeypatch.setattr(ai, "check_sources", lambda p, c: None)
    monkeypatch.setattr(ai, "find_picks", lambda *a: [dict(pick), {**pick, "ticker": "T01", "problem": "mangler kilde utenfor X"}])
    begin(world, cfg)
    s = run(world, cfg, "2027-01-01", "2027-01-11")
    ps = s["portfolios"]
    assert list(ps["speider"]["positions"]) == ["NEW"] and list(ps["speider-sektorfond"]["positions"]) == ["XLE:NEW"]
    for n, p in ps.items():
        if n.startswith("speiderlodd-"):
            (t,) = p["positions"]
            assert SECTORS[TICKERS.index(t) % 7] == "Energy"
    log = common.read_log("scout.jsonl")[0]
    assert log["session"] < trades(portfolio="speider")[0]["session"] and log["picks"][1]["rejected"]
    f = world.frames["NEW"]
    for day, v in zip([d for d in f.index if d >= pd.Timestamp("2027-01-12")], (8.5, 7.4, 6.4)):
        f.loc[day:, ["open", "close"]] = v
    s = run(world, cfg, "2027-01-12", "2027-01-15")
    assert not s["portfolios"]["speider-sektorfond"]["positions"]


def test_scout_refuses_what_has_already_risen():
    r = {"price": 10, "daily_value": 9e6, "market_cap": 1e9, "month_rise": 0.51}
    limits = {"min_daily_value": 5e6, "min_market_cap": 3e8}
    assert "steget" in bot.scout_problem(r, {"max_month_rise": 0.5}, limits)
    assert bot.scout_problem({**r, "month_rise": 0.4}, {"max_month_rise": 0.5}, limits) is None
    assert bot.scout_problem(None, {}, limits)


def test_damaged_file_stops_instead_of_restarting(world, cfg, tmp_path):
    (tmp_path / "state.json").write_text("{")
    world.at("2027-01-04")
    with pytest.raises(json.JSONDecodeError):
        bot.run_daily(cfg)


def test_start_needs_a_clear_choice_and_keeps_the_trial(world, cfg, tmp_path):
    begin(world, cfg)
    run(world, cfg, "2027-01-01", "2027-01-08")
    with pytest.raises(SystemExit):
        bot.start(cfg)
    bot.start(cfg, real=True)
    assert common.load("state.json")["real"] and not trades()
    assert list((tmp_path / "archive").glob("*/trades.jsonl"))


def test_nothing_runs_when_it_is_switched_off(monkeypatch):
    assert common.config()["ai_enabled"] is False       # the trial buys at random
    monkeypatch.setattr(common, "config", lambda: {"enabled": False})
    monkeypatch.setattr(bot, "run_daily", lambda c: pytest.fail("skulle ikke kjørt"))
    bot.main(["daily"])


def test_ai_check_scores_ten_companies_and_buys_nothing(world, cfg, monkeypatch):
    cfg["ai_enabled"] = False
    begin(world, cfg)
    before = run(world, cfg, "2027-01-01", "2027-01-08")
    monkeypatch.setattr(bot, "score_candidates", lambda c, cs: {x["ticker"]: {"score": 50, "reason": "r"} for x in cs})
    bot.run_check(cfg)
    assert len(common.load("ai_check.json")) == 10 and common.load("state.json") == before


# --- found by the independent review

def news_run(cfg, monkeypatch, serious, codes=()):
    items = [{"id": t, "ticker": t, "url": "u", "title": "t", "codes": ["4.02"] if t in codes else []} for t in TICKERS]
    common.save("news_seen.json", {})
    monkeypatch.setattr(bot.news, "collect", lambda *a: (items, []))
    monkeypatch.setattr(ai, "check_news", lambda *a: [
        {"id": t, "ticker": t, "serious": True, "kind": "annet", "summary": "s"} for t in serious])
    bot.run_news(cfg)
    return common.load("blocked.json")


def test_ai_cannot_block_most_candidates_and_tarjei_is_told(world, cfg, monkeypatch):
    begin(world, cfg)
    run(world, cfg, "2027-01-01", "2027-01-08")
    assert list(news_run(cfg, monkeypatch, TICKERS, codes=["T03"])) == ["T03"]
    assert any("kan være en feil" in m for m in world.sent)
    assert set(news_run(cfg, monkeypatch, ["T04", "T05"])) == {"T03", "T04", "T05"}
    assert "T04" in world.sent[-1]


def test_two_bad_quarters_never_sell_for_the_scout(world, cfg):
    begin(world, cfg)
    run(world, cfg, "2027-01-01", "2027-02-12")
    s = common.load("state.json")
    held_stock = dict(s["portfolios"]["jeger"]["positions"]["T00"])
    for name in ("speider", "speiderlodd-000"):
        s["portfolios"][name]["positions"]["T00"] = dict(held_stock)
    s["bad_accounts"], s["accounts_week"] = ["T00"], bot.week("2027-02-15")
    common.save("state.json", s)
    s = run(world, cfg, "2027-02-16", "2027-02-17")
    assert "T00" not in s["portfolios"]["jeger"]["positions"]
    assert "T00" in s["portfolios"]["speider"]["positions"] and "T00" in s["portfolios"]["speiderlodd-000"]["positions"]


def test_stop_can_be_lifted_by_hand(world, cfg):
    begin(world, cfg)
    with pytest.raises(SystemExit):
        bot.resume()
    s = common.load("state.json")
    s["portfolios"]["jeger"].update(halted=True, value=4900.0)
    common.save("state.json", s)
    bot.resume()
    p = common.load("state.json")["portfolios"]["jeger"]
    assert not p["halted"] and p["peak"] == 4900.0


def test_ai_is_off_by_default():
    assert common.config()["ai_enabled"] is False


def test_ai_news_cannot_replace_a_notice_to_the_sec(world, cfg, monkeypatch):
    begin(world, cfg)
    run(world, cfg, "2027-01-01", "2027-01-08")
    extra = [{"id": t + "x", "ticker": t, "url": "u", "title": "t"} for t in TICKERS]
    sec_item = {"id": "s", "ticker": "T05", "url": "u", "title": "t", "codes": ["1.03"]}
    common.save("news_seen.json", {})
    monkeypatch.setattr(bot.news, "collect", lambda *a: ([sec_item] + extra, []))
    monkeypatch.setattr(ai, "check_news", lambda *a: [
        {"id": i["id"], "ticker": i["ticker"], "serious": True, "kind": "annet", "summary": "s"} for i in extra])
    bot.run_news(cfg)
    assert common.load("blocked.json") == {"T05": "konkurs eller konkursbeskyttelse"}
