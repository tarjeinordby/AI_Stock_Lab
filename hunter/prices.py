"""Daily prices from Yahoo, turned back into the prices that were quoted on the day.

Yahoo divides old prices and dividends by every later split. The portfolios hold the share
count from the day itself, so a session handled late would otherwise be valued wrongly.
"""

import time

import pandas as pd
import yfinance as yf

from modules.market_data import StalePriceDataError

BENCHMARKS = ["SPY", "IJR"]
SECTOR_ETF = {"Communication Services": "XLC", "Consumer Discretionary": "XLY", "Consumer Staples": "XLP",
              "Energy": "XLE", "Financials": "XLF", "Health Care": "XLV", "Industrials": "XLI",
              "Information Technology": "XLK", "Materials": "XLB", "Real Estate": "XLRE", "Utilities": "XLU"}


def as_quoted(df):
    """df: Yahoo's Open, Close, Volume, Dividends, Stock Splits. Undo the later splits."""
    df = df.dropna(subset=["Close"])
    if df.empty:
        return None
    splits = df["Stock Splits"].fillna(0).replace(0, 1.0)
    later = splits[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return pd.DataFrame({
        "open": df["Open"] * later, "close": df["Close"] * later, "volume": df["Volume"] / later,
        "dividend": df["Dividends"].fillna(0) * later, "split": splits.where(splits != 1.0, 0.0),
        "later_splits": later}, index=pd.DatetimeIndex(df.index).tz_localize(None).normalize())


def download(tickers, start, chunk=100):
    out, tickers = {}, sorted(set(tickers))
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        raw = yf.download(tickers=part, start=start, interval="1d", auto_adjust=False, actions=True,
                          group_by="ticker", threads=True, progress=False)
        for t in part:
            if raw is not None and not raw.empty and t in raw.columns.get_level_values(0):
                q = as_quoted(raw[t])
                if q is not None:
                    out[t] = q
    return out


def bars_for(frames, session):
    """{ticker: bar} for one session. A stock without a price that day is left out."""
    day, out = pd.Timestamp(session), {}
    for t, df in frames.items():
        if day in df.index:
            row = df.loc[day]
            if row["close"] > 0:
                out[t] = {"open": float(row["open"]) if row["open"] > 0 else None, "close": float(row["close"]),
                          "dividend": float(row["dividend"]), "split": float(row["split"])}
    return out


def fetch_ready(tickers, start, session, min_share=0.80, attempts=3, wait=300, sleep_fn=time.sleep):
    """Download, and retry until the source has the session. Raises StalePriceDataError otherwise."""
    for attempt in range(1, attempts + 1):
        frames = download(tickers, start)
        bars = bars_for(frames, session)
        have = sum(t in bars for t in set(tickers))
        if all(b in bars for b in BENCHMARKS) and have >= min_share * len(set(tickers)):
            return frames
        print(f"Forsøk {attempt}/{attempts}: {have} av {len(set(tickers))} aksjer har kurs for {session}")
        if attempt < attempts:
            sleep_fn(wait)
    raise StalePriceDataError(f"Kursene for {session} er ikke klare")
