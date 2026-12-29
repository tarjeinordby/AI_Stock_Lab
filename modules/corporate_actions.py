"""
Splits, dividends and takeovers for held positions.

Splits and dividends come from the dates recorded by the price source, never from a
guess based on how far a price fell. Takeovers are entered by hand, with a source, in
config/corporate_events.yml, because the price source only stops delivering prices.

Every event applied is stored inside the strategy state itself (state["corporate_actions"]),
in the same atomic file write as the share and cash change. An event can therefore never be
applied twice, and a log row lost in a crash is written back to trades.csv on the next run.
"""

import hashlib
import time
from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf

from modules.state import now_utc

EVENTS_FILE = Path(__file__).parent.parent / "config" / "corporate_events.yml"
_PRICE_FIELDS = ("avg_price", "last_price", "highest_price", "pyramid_min_price")
# A move outside this range since the last price may be a split the source has not recorded
# yet (3:2 gives 0.67). When splits could not be checked at all, the range is narrower.
_UNEXPLAINED = (0.72, 1.40)
_UNCHECKED = (0.85, 1.18)


class CorporateActionDataError(RuntimeError):
    """Raised when splits and dividends cannot be checked at all."""


def load_mergers(path=EVENTS_FILE):
    with open(path) as f:
        return (yaml.safe_load(f) or {}).get("mergers", [])


def fetch_corporate_actions(start_dates, session_date, attempts=3, wait_seconds=60, sleep_fn=time.sleep):
    """Fetch recorded splits and dividends, retrying when the source does not answer."""
    for attempt in range(1, attempts + 1):
        try:
            return _fetch_once(start_dates, session_date)
        except CorporateActionDataError as exc:
            print(f"Forsøk {attempt}/{attempts}: {exc}")
            if attempt == attempts:
                raise
            sleep_fn(wait_seconds)


def _fetch_once(start_dates, session_date):
    """
    Fetch recorded splits and dividends for {ticker: first date of interest}.

    Returns ({ticker: [{date, split, dividend}]}, [tickers without any data]).
    """
    if not start_dates:
        return {}, []
    tickers = sorted(start_dates)
    try:
        raw = yf.download(
            tickers=tickers, start=min(start_dates.values()),
            end=(pd.Timestamp(session_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            interval="1d", auto_adjust=False, actions=True, group_by="ticker",
            threads=True, progress=False,
        )
    except Exception as exc:
        raise CorporateActionDataError(f"Kan ikke hente splitter og utbytter: {exc}") from exc
    if raw is None or raw.empty:
        raise CorporateActionDataError("Kan ikke hente splitter og utbytter: tomt svar")

    events, missing = {}, []
    for ticker in tickers:
        df = raw[ticker] if ticker in raw.columns.get_level_values(0) else pd.DataFrame()
        if df.empty or df["Close"].dropna().empty:
            missing.append(ticker)
            continue
        found = []
        for day, row in df[["Stock Splits", "Dividends"]].fillna(0.0).iterrows():
            split, dividend = float(row["Stock Splits"]), float(row["Dividends"])
            if split or dividend:
                found.append({"date": day.strftime("%Y-%m-%d"), "split": split, "dividend": dividend})
        events[ticker] = found
    return events, missing


def _event_id(state, strategy, ticker, kind, date):
    key = f"{strategy}|{state.get('created_at')}|{ticker}|{kind}|{date}"
    return f"{kind.lower()}-" + hashlib.sha256(key.encode()).hexdigest()[:12]


def _log_row(event_id, strategy, action, ticker, session, shares, price, cash, reason):
    return {
        "date": session, "timestamp_utc": now_utc().isoformat(), "strategy": strategy,
        "action": action, "ticker": ticker, "shares": round(shares, 6), "price": round(price, 4),
        "value": cash, "cost": 0.0, "reason": reason, "execution_session": session,
        "net_cash_effect": cash, "order_id": event_id, "trade_id": event_id,
    }


def apply_to_strategy(state, trades_df, strategy, events, mergers, session_date):
    """
    Apply every event that hit a held position after it was bought, up to session_date.

    Mutates and returns (state, trades_df). The caller saves the state.
    """
    done = state.setdefault("corporate_actions", {})
    positions = state["positions"]

    for ticker in sorted(positions):
        pos = positions[ticker]
        bought = str(pos.get("buy_date"))
        relevant = sorted((e for e in events.get(ticker, []) if bought < e["date"] <= session_date),
                          key=lambda e: e["date"])
        for e in relevant:
            if e["dividend"]:
                event_id = _event_id(state, strategy, ticker, "DIVIDEND", e["date"])
                if event_id not in done:
                    # The source divides old dividends by every later split. Undo that for the
                    # splits this position has not been adjusted for yet.
                    later = 1.0
                    for other in relevant:
                        split_id = _event_id(state, strategy, ticker, "SPLIT", other["date"])
                        if other["split"] and other["date"] > e["date"] and split_id not in done:
                            later *= other["split"]
                    per_share = e["dividend"] * later
                    cash = round(pos["shares"] * per_share, 2)
                    state["cash"] += cash
                    done[event_id] = _log_row(event_id, strategy, "DIVIDEND", ticker, session_date,
                                              pos["shares"], per_share, cash, f"Utbytte {e['date']}")
            if e["split"]:
                event_id = _event_id(state, strategy, ticker, "SPLIT", e["date"])
                if event_id not in done:
                    old = pos["shares"]
                    pos["shares"] = old * e["split"]
                    for field in _PRICE_FIELDS:
                        if pos.get(field):
                            pos[field] = pos[field] / e["split"]
                    done[event_id] = _log_row(event_id, strategy, "SPLIT", ticker, session_date,
                                              pos["shares"] - old, 0.0, 0.0,
                                              f"Splitt {e['split']:g}:1 {e['date']}")

    for deal in mergers:
        ticker, date = deal["ticker"], str(deal["effective_date"])
        pos = positions.get(ticker)
        if not pos or not (str(pos.get("buy_date")) < date <= session_date):
            continue
        event_id = _event_id(state, strategy, ticker, "MERGER", date)
        per_share = float(deal.get("cash_per_share") or 0.0)
        if deal.get("stock_ratio"):
            per_share += float(deal["stock_ratio"]) * float(deal["stock_price"])
        cash = round(pos["shares"] * per_share, 2)
        state["cash"] += cash
        done[event_id] = _log_row(event_id, strategy, "MERGER", ticker, session_date,
                                  pos["shares"], per_share, cash, f"Oppkjøpt {date}")
        del positions[ticker]

    logged = set()
    if not trades_df.empty and "trade_id" in trades_df.columns:
        logged = set(trades_df["trade_id"].dropna().astype(str))
    rows = [row for event_id, row in done.items() if event_id not in logged]
    if rows:
        trades_df = pd.concat([trades_df, pd.DataFrame(rows)], ignore_index=True)
    return state, trades_df


def hold_unexplained_moves(states, execution_prices, valuation_prices, session_date, unchecked=()):
    """
    Pause trading for one session in a held stock whose price moved like a split, with no
    split recorded. A late split record would otherwise trigger a false stop-loss. If the
    price is still there next session it is accepted as real. A stock whose splits could not
    be checked (unchecked) stays paused until they can.

    Mutates the price caches and the positions. Returns the paused tickers.
    """
    paused = set()
    for state in states.values():
        for ticker, pos in state["positions"].items():
            price, last = execution_prices.get(ticker), pos.get("last_price")
            if not price or not last:
                continue
            low, high = _UNCHECKED if ticker in unchecked else _UNEXPLAINED
            if low < price / last < high:
                pos.pop("price_check_session", None)
            elif ticker in unchecked:
                pos["price_check_session"] = session_date
                paused.add(ticker)
                valuation_prices[ticker] = last
            elif pos.setdefault("price_check_session", session_date) == session_date:
                paused.add(ticker)
                valuation_prices[ticker] = last
            else:
                pos.pop("price_check_session")
    for ticker in paused:
        execution_prices.pop(ticker, None)
    return sorted(paused)


def find_positions_without_price(states, execution_prices):
    held = {t for state in states.values() for t in state["positions"]}
    return sorted(held - set(execution_prices))


def find_positions_without_analysis(states, strategies_payload):
    """Held stocks the signal has no rank for. Only the price stops protect them."""
    missing = set()
    for name, state in states.items():
        ranked = {c.get("ticker") for c in strategies_payload.get(name, {}).get("candidates", [])}
        missing |= set(state["positions"]) - ranked
    return sorted(missing)
