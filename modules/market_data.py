import time

import pandas as pd
import yfinance as yf

MIN_PRICE = 10
MIN_AVG_DOLLAR_VOLUME = 25_000_000

SUSPICIOUS_DAILY_MOVE = 0.15    # flag if >15% single-day change
SPLIT_DAILY_DROP = 0.40         # >40% drop = possible split
MAX_ZERO_VOLUME_DAYS = 3        # exclude if 0 volume for 3+ consecutive days
_SPLIT_RATIOS = [2, 3, 4, 5, 10]


FINAL_PRICE_DELAY_MINUTES = 20  # Yahoo quotes lag; the bar is not final right at the close
MIN_FRESH_SHARE = 0.80          # below this share of tickers with the session's bar: stop


class StalePriceDataError(RuntimeError):
    """Raised when the price source does not have the session the signal is about."""


def _detect_split_ratio(pct_drop):
    """Guess split ratio from price drop. pct_drop is negative (e.g. -0.50 for 2:1)."""
    for ratio in _SPLIT_RATIOS:
        expected = 1 - (1.0 / ratio)   # 2:1 → 0.50, 3:1 → 0.667, etc.
        if abs(abs(pct_drop) - expected) < 0.06:
            return ratio
    return None


def run_data_quality_checks(market_data):
    """
    Scan market_data for suspicious prices, zero-volume streaks, and possible splits.

    Fixes applied in-place:
      - Suspicious price (>15%, not split): last Close replaced with previous day's Close
      - Zero-volume streak (>=3 days): ticker removed from market_data

    Returns (market_data, quality_report) where quality_report = {
        "price_flags":      [{ticker, pct_change, last_price, prev_price}],
        "volume_excluded":  [{ticker, zero_days}],
        "split_detected":   [{ticker, pct_drop, ratio, last_price, prev_price}],
    }
    """
    price_flags = []
    volume_excluded = []
    split_detected = []
    to_remove = set()

    for ticker, df in list(market_data.items()):
        if ticker in ("SPY", "QQQ"):
            continue

        # --- Volume: exclude if 0/NaN for >= MAX_ZERO_VOLUME_DAYS consecutive days ---
        if "Volume" in df.columns and len(df) >= MAX_ZERO_VOLUME_DAYS:
            streak = 0
            for v in df["Volume"].iloc[::-1]:
                if pd.isna(v) or v == 0:
                    streak += 1
                else:
                    break
            if streak >= MAX_ZERO_VOLUME_DAYS:
                volume_excluded.append({"ticker": ticker, "zero_days": streak})
                to_remove.add(ticker)
                continue

        # --- Price checks ---
        close = df["Close"]
        if len(close) < 2:
            continue
        last_price = float(close.iloc[-1])
        prev_price = float(close.iloc[-2])
        if prev_price <= 0 or last_price <= 0:
            continue

        pct_change = (last_price / prev_price) - 1

        # Split: >40% single-day drop
        if pct_change <= -SPLIT_DAILY_DROP:
            ratio = _detect_split_ratio(pct_change)
            split_detected.append({
                "ticker": ticker,
                "pct_drop": round(pct_change, 4),
                "ratio": ratio,
                "last_price": last_price,
                "prev_price": prev_price,
            })
            continue

        # Suspicious move: >15% in one day — replace last Close with prev to protect technicals
        if abs(pct_change) > SUSPICIOUS_DAILY_MOVE:
            fixed_df = df.copy()
            fixed_df.iloc[-1, fixed_df.columns.get_loc("Close")] = prev_price
            market_data[ticker] = fixed_df
            price_flags.append({
                "ticker": ticker,
                "pct_change": round(pct_change, 4),
                "last_price": last_price,
                "prev_price": prev_price,
            })

    for ticker in to_remove:
        del market_data[ticker]

    quality_report = {
        "price_flags": price_flags,
        "volume_excluded": volume_excluded,
        "split_detected": split_detected,
    }

    total = len(price_flags) + len(volume_excluded) + len(split_detected)
    if total:
        print(f"⚠️ Datakvalitet: {total} problem(er) oppdaget")
        for f in price_flags:
            sign = "+" if f["pct_change"] > 0 else ""
            print(f"  ⚠️ {f['ticker']} {sign}{f['pct_change']:.0%} — mulig feil, bruker forrige kurs")
        for v in volume_excluded:
            print(f"  ⚠️ {v['ticker']} — 0 volum {v['zero_days']} dager, ekskludert")
        for s in split_detected:
            ratio_str = f" ({s['ratio']}:1 split?)" if s["ratio"] else ""
            print(f"  ⚠️ {s['ticker']} {s['pct_drop']:.0%}{ratio_str} — mulig split")

    return market_data, quality_report


def extract_ticker_data(raw, ticker):
    try:
        if raw is None or raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            if ticker not in raw.columns.get_level_values(0):
                return None
            df = raw[ticker].copy()
        else:
            df = raw.copy()
        needed = ["Open", "High", "Low", "Close", "Volume"]
        for col in needed:
            if col not in df.columns:
                return None
        df = df[needed].dropna()
        if len(df) < 260:
            return None
        return df
    except Exception:
        return None


def download_daily_data(tickers, chunk_size=80):
    all_data = {}
    total_chunks = (len(tickers) + chunk_size - 1) // chunk_size
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        chunk_num = i // chunk_size + 1
        print(f"Henter prisdata chunk {chunk_num}/{total_chunks} ({len(chunk)} tickere)...")
        try:
            raw = yf.download(
                tickers=chunk,
                period="2y",
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            for ticker in chunk:
                df = extract_ticker_data(raw, ticker)
                if df is not None and not df.empty:
                    all_data[ticker] = df
        except Exception as e:
            print(f"Nedlastingsfeil chunk {chunk_num}: {e}")
    print(f"Prisdata hentet for {len(all_data)}/{len(tickers)} tickere")
    return all_data


def seconds_until_final(close_utc, now_utc=None):
    """Seconds left until the closing prices for a session can be treated as final."""
    now = now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")
    ready = close_utc + pd.Timedelta(minutes=FINAL_PRICE_DELAY_MINUTES)
    return max(0, int((ready - now).total_seconds()))


def align_to_session(market_data, session_date, expected_count=None):
    """
    Keep only data that ends exactly on session_date.

    Bars after the session (a trading day still in progress) are cut away. Tickers whose
    last bar is older are left out and listed, never analysed with old prices. Raises
    StalePriceDataError when SPY/QQQ or more than 20% of the tickers lack the session.
    """
    session = pd.Timestamp(session_date)
    kept, stale = {}, []
    for ticker, df in market_data.items():
        dates = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
        df = df[dates <= session]
        if df.empty or dates[dates <= session][-1] != session:
            stale.append(ticker)
        else:
            kept[ticker] = df

    missing_benchmarks = [t for t in ("SPY", "QQQ") if t not in kept]
    total = max(len(market_data), expected_count or 0)
    share = len(kept) / total if total else 0.0
    if missing_benchmarks or share < MIN_FRESH_SHARE:
        raise StalePriceDataError(
            f"Kurser for {session_date} er ikke klare: {len(kept)} av {total} aksjer har dem"
            + (f", mangler {'/'.join(missing_benchmarks)}" if missing_benchmarks else "")
        )
    if stale:
        print(f"⚠️ {len(stale)} aksjer uten kurs for {session_date}, holdt utenfor: {', '.join(sorted(stale)[:20])}")
    return kept, {"session": session_date, "stale_tickers": sorted(stale)}


def download_session_data(tickers, session_date, attempts=4, wait_seconds=600, sleep_fn=time.sleep):
    """Download daily data, retrying while the source has not published session_date yet."""
    for attempt in range(1, attempts + 1):
        try:
            return align_to_session(download_daily_data(tickers), session_date, expected_count=len(tickers))
        except StalePriceDataError as exc:
            print(f"Forsøk {attempt}/{attempts}: {exc}")
            if attempt == attempts:
                raise
            sleep_fn(wait_seconds)


def get_latest_price(ticker, fallback_price=None):
    try:
        data = yf.download(
            tickers=ticker,
            period="5d",
            interval="1m",
            auto_adjust=False,
            progress=False,
            prepost=False,
        )
        if data is not None and not data.empty:
            close = data["Close"].squeeze().dropna()
            if not close.empty:
                price = float(close.iloc[-1])
                if price > 0:
                    return price
    except Exception as e:
        print(f"Intraday pris feilet for {ticker}: {e}")
    return fallback_price


def get_price_cached(ticker, fallback_price, price_cache):
    if ticker in price_cache:
        return price_cache[ticker]
    price = get_latest_price(ticker, fallback_price)
    price_cache[ticker] = price
    return price


def prefetch_open_prices(tickers, fallback_prices=None, chunk_size=80):
    """
    Batch-fetch today's opening prices for execute-mode fills (MOO model).
    Falls back to fallback_prices[ticker] (yesterday's close) when unavailable.
    Returns {ticker: price} for all tickers with a known price.
    """
    if not tickers:
        return {}
    if fallback_prices is None:
        fallback_prices = {}
    cache = {}

    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        try:
            raw = yf.download(
                tickers=chunk,
                period="2d",
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if raw is None or raw.empty:
                continue
            for ticker in chunk:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        if ticker not in raw.columns.get_level_values(0):
                            continue
                        open_s = raw[ticker]["Open"].dropna()
                    else:
                        open_col = raw["Open"]
                        open_s = (open_col if isinstance(open_col, pd.Series) else open_col.squeeze()).dropna()
                    if not open_s.empty:
                        price = float(open_s.iloc[-1])
                        if price > 0:
                            cache[ticker] = price
                except Exception:
                    pass
        except Exception as e:
            print(f"prefetch_open_prices feil: {e}")

    for ticker in tickers:
        if ticker not in cache and fallback_prices.get(ticker):
            cache[ticker] = fallback_prices[ticker]

    print(f"Åpningspriser (valuation): {len(cache)}/{len(tickers)} tickere")
    return cache


def prefetch_execution_prices(tickers, session_date, chunk_size=80):
    """
    Batch-fetch opening prices for fills on session_date (next_session_daily_open_v1 model).

    Strict: a ticker is included only when the downloaded data contains a row
    whose date matches session_date exactly and whose Open is positive.
    No fallback of any kind is applied — callers must treat a missing ticker
    as "no fill for this session".

    Returns {ticker: price}.
    """
    if not tickers:
        return {}
    session_ts = pd.Timestamp(session_date).normalize()
    cache = {}

    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        try:
            raw = yf.download(
                tickers=chunk,
                period="5d",
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if raw is None or raw.empty:
                continue
            for ticker in chunk:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        if ticker not in raw.columns.get_level_values(0):
                            continue
                        ticker_df = raw[ticker].dropna(how="all")
                    else:
                        ticker_df = raw.dropna(how="all")
                    idx_norm = ticker_df.index.normalize()
                    row = ticker_df[idx_norm == session_ts]
                    if row.empty:
                        continue
                    price = float(row["Open"].iloc[0])
                    if price > 0:
                        cache[ticker] = price
                except Exception:
                    pass
        except Exception as e:
            print(f"prefetch_execution_prices feil: {e}")

    n_missing = len(tickers) - len(cache)
    print(
        f"Execution prices (next_session_daily_open_v1 {session_date}): "
        f"{len(cache)}/{len(tickers)} tickere"
    )
    if n_missing > 0:
        print(f"  {n_missing} tickere mangler gyldig åpningspris — ingen fill for disse")
    return cache


def _get_latest_close_from_raw(raw, ticker):
    """Extract latest close price for a ticker from a yf.download result."""
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            if ticker not in raw.columns.get_level_values(0):
                return None
            close = raw[ticker]["Close"].dropna()
        else:
            close = raw["Close"].squeeze().dropna()
        if close.empty:
            return None
        return float(close.iloc[-1])
    except Exception:
        return None


def compute_premarket_moves(tickers, prev_prices, chunk_size=40):
    """
    Fetch pre-market prices (including pre/post session) and compute
    % change vs prev_prices (yesterday's close from signal).

    Returns {ticker: pct_change} for all tickers with data.
    """
    if not tickers:
        return {}

    moves = {}
    print(f"Henter pre-market priser for {len(tickers)} tickere...")

    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        try:
            raw = yf.download(
                tickers=chunk,
                period="1d",
                interval="1m",
                auto_adjust=False,
                prepost=True,
                group_by="ticker",
                progress=False,
            )
            if raw is None or raw.empty:
                continue

            for ticker in chunk:
                prev = prev_prices.get(ticker)
                if not prev or prev <= 0:
                    continue
                current = _get_latest_close_from_raw(raw, ticker)
                if current and current > 0:
                    moves[ticker] = (current / prev) - 1

        except Exception as e:
            print(f"  Pre-market chunk feil: {e}")

    flagged = {t: m for t, m in moves.items() if abs(m) > 0.04}
    if flagged:
        print(f"Pre-market bevegelser >4%: {len(flagged)} tickere")
        for t, m in sorted(flagged.items(), key=lambda x: -abs(x[1])):
            arrow = "↑" if m > 0 else "↓"
            print(f"  {t}: {m:+.1%} {arrow}")
    else:
        print("Pre-market: ingen bevegelser >4%")

    return moves


def get_vix():
    try:
        data = yf.download(
            tickers="^VIX",
            period="5d",
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        if data is not None and not data.empty:
            close = data["Close"].squeeze().dropna()  # squeeze: DataFrame→Series
            if not close.empty:
                vix = float(close.iloc[-1])
                print(f"VIX: {vix:.1f}")
                return vix
    except Exception as e:
        print(f"VIX feil: {e}")
    return None
