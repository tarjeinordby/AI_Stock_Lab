"""The base list (S&P 400 and 600), and the monthly check against the fixed requirements."""

import io
import json
from datetime import date, timedelta

import pandas as pd
import requests

from hunter import prices, sec
from hunter.common import ROOT

STATIC = ROOT / "base_list.json"
MAX_UNREACHABLE = 0.10


def fetch_index(n):
    r = requests.get(f"https://en.wikipedia.org/wiki/List_of_S%26P_{n}_companies",
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    t = pd.read_html(io.StringIO(r.text))[0]
    rows = {}
    for _, x in t.iterrows():
        ticker = str(x["Symbol"]).strip().replace(".", "-")
        rows[ticker] = {"name": str(x["Security"]), "sector": str(x["GICS Sector"]), "index": n}
        if "CIK" in t.columns and pd.notna(x["CIK"]):
            rows[ticker]["cik"] = int(x["CIK"])
    if not 0.9 * n <= len(rows) <= 1.1 * n:
        raise ValueError(f"S&P {n}: uventet antall ({len(rows)})")
    return rows


def base_list(indexes):
    """{ticker: name, sector, index, cik}. Uses the stored copy for an index that cannot be read."""
    with open(STATIC, encoding="utf-8") as f:
        stored = json.load(f)
    ciks, out, notes = sec.cik_map(), {}, []
    for n in indexes:
        try:
            rows = fetch_index(n)
        except (requests.RequestException, ValueError, KeyError) as exc:
            rows = {t: c for t, c in stored.items() if c["index"] == n}
            notes.append(f"S&P {n}: bruker lagret liste ({type(exc).__name__})")
        out.update(rows)
    for t, c in out.items():
        c.setdefault("cik", stored.get(t, {}).get("cik") or ciks.get(t))
    return out, notes


def examine(companies, session, rules, min_share=0.80):
    """Check every company. Returns {ticker: result}; result["fails"] is empty for a candidate."""
    start = (date.fromisoformat(session) - timedelta(days=130)).isoformat()
    frames = prices.fetch_ready(list(companies) + prices.BENCHMARKS, start, session, min_share)
    bars = prices.bars_for(frames, session)
    out, unreachable, passed, unchecked = {}, [], 0, 0
    for t, c in sorted(companies.items()):
        res = {"ticker": t, "name": c["name"], "sector": c["sector"], "cik": c.get("cik"), "fails": []}
        out[t] = res
        if t not in bars:
            res["fails"].append("mangler kurs")
            continue
        df = frames[t].loc[:session]
        res["price"] = bars[t]["close"]
        res["daily_value"] = float((df["close"] * df["volume"]).tail(63).mean())
        # split-adjusted, so that a split does not look like a rise
        adjusted = df["close"] / df["later_splits"]
        res["month_rise"] = float(adjusted.iloc[-1] / adjusted.iloc[-22] - 1) if len(adjusted) >= 22 else None
        if res["daily_value"] < rules["min_daily_value"]:
            res["fails"].append("handles for lite")
            continue
        if not c.get("cik"):
            res["fails"].append("mangler kobling til SEC")
            continue
        try:
            fig = sec.key_figures(sec.company_facts(c["cik"]), session)
            sic = c.get("sic") or (sec.submissions(c["cik"]).get("sic") if c.get("check_sic") else 0)
        except sec.SecError:
            unreachable.append(t)
            res["fails"].append("SEC svarte ikke")
            continue
        if fig["shares"] and fig["shares_date"]:
            for r in df["split"][df.index > fig["shares_date"]]:
                fig["shares"] *= r or 1
        res["figures"] = fig
        res["market_cap"] = res["price"] * fig["shares"] if fig["shares"] else None
        res["fails"] = sec.check_requirements(fig, res["price"], res["daily_value"], c["sector"], sic, rules)
        if not res["fails"]:
            passed += 1
            # the SEC's data can lack a report that is already filed, for example the one after a large acquisition
            try:
                newest = sec.newest_report(sec.submissions(c["cik"]), session)
            except sec.SecError:
                unchecked += 1
                res["fails"].append("SEC svarte ikke")
                continue
            if newest and (date.fromisoformat(newest) - date.fromisoformat(fig["period_end"])).days > 10:
                res["fails"].append("tallene er eldre enn siste rapport")
    if len(unreachable) > MAX_UNREACHABLE * max(len(companies), 10):
        raise sec.SecError(f"SEC svarte ikke for {len(unreachable)} av {len(companies)} selskaper")
    if unchecked > MAX_UNREACHABLE * max(passed, 10):
        raise sec.SecError(f"SEC svarte ikke for {unchecked} av {passed} mulige kandidater")
    return out


def candidates(results):
    return [r for _, r in sorted(results.items()) if not r["fails"]]
