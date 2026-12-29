"""Run the bot over old sessions with real prices and the accounts filed by each day. No AI, no messages.

    python -m hunter.replay 2025-12-31 2026-12-28 <folder for downloads and results>

The company list is today's, so companies that have since left the indexes are missing and the
result is probably somewhat too good.
"""

import json
import pickle
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from hunter import bot, common, prices, sec, universe
from modules.exchange_calendar import nth_session_after, session_close_utc


def _stored(path, make):
    if not path.exists():
        path.write_bytes(pickle.dumps(make()))
    return pickle.loads(path.read_bytes())


def _facts(companies, end):
    out = {}
    for cik in sorted({c["cik"] for c in companies.values() if c.get("cik")}):
        try:
            out[cik] = sec.known_facts(sec.company_facts(cik), date.fromisoformat(end))
        except sec.SecError as exc:
            print(exc)
    return out


def run(start, end, folder):
    folder.mkdir(parents=True, exist_ok=True)
    companies = json.loads(universe.STATIC.read_text(encoding="utf-8"))
    facts = _stored(folder / f"facts-{end}.pkl", lambda: _facts(companies, end))
    first = (date.fromisoformat(start) - timedelta(days=200)).isoformat()
    frames = _stored(folder / f"prices-{start}-{end}.pkl", lambda: prices.download(
        list(companies) + prices.BENCHMARKS + list(prices.SECTOR_ETF.values()), first))
    clock, messages = {}, []

    def facts_for(cik):
        if cik not in facts:
            raise sec.SecError("mangler regnskap")
        return facts[cik]

    def no_network(*args, **kwargs):
        raise AssertionError("the replay must not use the network")

    def at(session):
        clock.update(session=session, now=(session_close_utc(session) + pd.Timedelta(hours=1)).to_pydatetime())

    common.DATA = folder / "data"
    shutil.rmtree(common.DATA, ignore_errors=True)
    common.utc_now = lambda: clock["now"]
    common.alert = lambda text: messages.append(f"{clock['session']}\n{text}")
    bot.last_completed_session = lambda: clock["session"]
    prices.download = lambda tickers, begin, chunk=100: {
        t: f for t in set(tickers) if t in frames and len(f := frames[t][begin:clock["session"]])}
    sec.company_facts, sec._get = facts_for, no_network
    sec.submissions = lambda cik: {"sic": 0, "filings": {"recent": {k: [] for k in (
        "form", "filingDate", "reportDate", "accessionNumber", "primaryDocument", "items", "acceptanceDateTime")}}}
    universe.base_list = lambda indexes: ({t: c for t, c in companies.items() if c["index"] in indexes}, [])

    cfg = {**common.config(), "enabled": True, "ai_enabled": False}
    at(start)
    bot.start(cfg)
    while clock["session"] < end:
        at(nth_session_after(clock["session"], 1))
        bot.run_daily(cfg)
    (folder / "messages.txt").write_text("\n\n".join(messages), encoding="utf-8")
    return common.read_log("history.jsonl")


if __name__ == "__main__":
    rows = run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
    for name in ("SPY", "IJR", "lodd-midt", "jeger"):
        v = pd.Series([r[name] for r in rows])
        print(f"{name}: {v.iloc[-1] / common.config()['start_cash'] - 1:+.1%}, største fall {(v / v.cummax() - 1).min():.1%}")
