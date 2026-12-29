"""
V2B.2 — Daily shadow observation runner.

Records V2 factor scores to the V2B ledger for prospective OOS evaluation.

SHADOW ONLY:
  order_creation_blocked = True is a structural invariant.
  This module never creates orders, fills, or trades.
  No V1 execution modules are imported.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from modules.exchange_calendar import (
    CalendarUnavailableError,
    is_trading_session,
    intended_execution_session as _calendar_next_session,
)
from modules.v2_claude_shadow import shadow_unavailable, validate_claude_shadow_output
from modules.v2_strategy import (
    V2_MODEL_VERSION,
    V2_PORTFOLIO_VERSION,
    V2_STRATEGIES,
    build_momentum_factor,
    build_quality_factor,
    build_safety_factor,
    build_value_factor,
    build_v2_factor_scores,
)
from modules.v2b_ledger import (
    ConflictError,
    CorruptionError,
    create_observation,
    get_observation_status,
    provenance_entry,
    make_ticker_record,
    transition_observation,
)
from modules.versioning import get_model_config_hash, get_portfolio_config_hash

# ── Structural invariant ──────────────────────────────────────────────────────
# Never set to False. Any code path that would set this to False violates the
# V2B boundary and must be rejected fail-closed.
_ORDER_CREATION_BLOCKED: bool = True

# Shadow strategies recorded by this runner
_FACTOR_ONLY = "Factor_Only_Core_V2"
_CLAUDE_SHADOW = "Factor_Plus_Claude_Shadow_V2"

# Max calendar-day gap between last price close and as_of_date
_DEFAULT_MAX_PRICE_STALENESS_DAYS: int = 5

# Minimum fraction of 4 factors needed for a ticker to count as "valid"
_MIN_FACTOR_COVERAGE: float = 0.25

_DATA_QUALITY_OK_COVERAGE: float = 0.90
_DATA_QUALITY_DEGRADED_COVERAGE: float = 0.70

# Claude analysis fields: all "unavailable" → not a genuine analysis
_CLAUDE_ANALYSIS_FIELDS: frozenset[str] = frozenset({
    "signal_direction", "evidence_strength", "guidance_change",
    "estimate_revision_direction", "margin_trend", "earnings_quality",
    "capital_allocation_quality", "catalyst_strength", "uncertainty",
})


# ── Exceptions ────────────────────────────────────────────────────────────────

class SessionRejectedError(Exception):
    """as_of_date is not a NYSE trading session (weekend, holiday, or calendar error)."""


class StaleDataError(Exception):
    """Price or fundamental data is too old or temporally invalid."""


class SafetyBoundaryError(RuntimeError):
    """Raised fail-closed when a V2B safety invariant would be violated."""


class RecordBuildError(Exception):
    """Raised when a ticker record cannot be built from available data."""


# ── Result type ───────────────────────────────────────────────────────────────

@dataclass
class ShadowRunResult:
    status: str  # COMPLETED | FAILED_DATA | FAILED_VALIDATION | IDEMPOTENT_MATCH | CONFLICT
    observation_key: str | None
    intended_execution_session: str | None
    quant_ticker_count: int = 0
    claude_ticker_count: int = 0
    claude_available: bool = False
    status_detail: str = ""  # e.g. "quant_observation_completed|claude_shadow_not_collected"
    error: str | None = None
    detail: str | None = None


# ── Safety guard ──────────────────────────────────────────────────────────────

def _assert_order_creation_blocked() -> None:
    """Fail-closed check. Called at entry of every public function."""
    if not _ORDER_CREATION_BLOCKED:
        raise SafetyBoundaryError(
            "V2B invariant violated: _ORDER_CREATION_BLOCKED must always be True. "
            "This runner must never create orders, fills, or trades."
        )


# ── Session validation ────────────────────────────────────────────────────────

def validate_session(as_of_date: str) -> str:
    """
    Validate as_of_date is a NYSE trading session.

    Returns the intended_execution_session (next NYSE session after as_of_date).
    Raises SessionRejectedError for weekends, holidays, or calendar failures.
    """
    _assert_order_creation_blocked()
    try:
        if not is_trading_session(as_of_date):
            raise SessionRejectedError(
                f"as_of_date {as_of_date!r} is not a NYSE trading session "
                "(weekend, holiday, or market closed)"
            )
        return _calendar_next_session(as_of_date)
    except SessionRejectedError:
        raise
    except CalendarUnavailableError as exc:
        raise SessionRejectedError(f"NYSE calendar unavailable: {exc}") from exc


# ── Data validation ───────────────────────────────────────────────────────────

def validate_data_cutoff(data_cutoff_at: str, as_of_date: str) -> None:
    """
    Validate data_cutoff_at:
    - Must be a timezone-aware ISO 8601 datetime string
    - Must not fall on a later New York date than as_of_date (future data rejected).
      as_of_date is a New York date, so a run after 00:00 UTC can still be the same day.

    Raises StaleDataError on any violation.
    """
    _assert_order_creation_blocked()
    if not isinstance(data_cutoff_at, str) or not data_cutoff_at.strip():
        raise StaleDataError("data_cutoff_at must be a non-empty ISO 8601 string")

    try:
        normalized = data_cutoff_at.strip().replace("Z", "+00:00")
        cutoff_dt = datetime.fromisoformat(normalized)
    except (ValueError, AttributeError) as exc:
        raise StaleDataError(
            f"data_cutoff_at {data_cutoff_at!r} is not valid ISO 8601: {exc}"
        ) from exc

    if cutoff_dt.tzinfo is None:
        raise StaleDataError(
            f"data_cutoff_at {data_cutoff_at!r} must include timezone info (e.g. +00:00)"
        )

    # Reject if cutoff is after end-of-day on as_of_date, in New York time
    cutoff_ny_date = cutoff_dt.astimezone(ZoneInfo("America/New_York")).date()
    if cutoff_ny_date > datetime.fromisoformat(as_of_date).date():
        raise StaleDataError(
            f"data_cutoff_at ({data_cutoff_at}) is after end-of-day on as_of_date "
            f"({as_of_date}) — refusing to use data from the future"
        )


def _get_last_valid_price_date(
    df: pd.DataFrame | None,
    as_of_date: str,
) -> pd.Timestamp | None:
    """
    Return the latest index date that is <= as_of_date.

    Normalizes timezone-aware indices to UTC-naive for comparison.
    Future rows (index > as_of_date) are excluded.
    Returns None if the DataFrame is empty or has no rows on or before as_of_date.
    """
    if df is None or df.empty:
        return None
    as_of_ts = pd.Timestamp(as_of_date)
    idx = df.index
    if hasattr(idx, "tz") and idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    valid = idx[idx <= as_of_ts]
    return valid.max() if not valid.empty else None


def _classify_price_tickers(
    price_data: dict[str, pd.DataFrame],
    as_of_date: str,
    max_staleness_days: int,
) -> tuple[dict, set[str], set[str]]:
    """
    Classify tickers by price availability relative to as_of_date.

    Returns:
        last_dates:     ticker → last valid price date (<= as_of_date), or None
        stale:          tickers whose last valid date is > max_staleness_days before as_of_date
        missing_price:  tickers with no price rows on or before as_of_date

    Future rows (index > as_of_date) are never counted as the last price date.
    """
    as_of_ts = pd.Timestamp(as_of_date)
    last_dates: dict = {}
    stale: set[str] = set()
    missing_price: set[str] = set()
    for ticker, df in price_data.items():
        last_date = _get_last_valid_price_date(df, as_of_date)
        last_dates[ticker] = last_date
        if last_date is None:
            missing_price.add(ticker)
        else:
            gap = (as_of_ts - last_date).days
            if gap > max_staleness_days:
                stale.add(ticker)
    return last_dates, stale, missing_price


# ── Factor computation ────────────────────────────────────────────────────────

def _is_finite(x: Any) -> bool:
    if x is None:
        return False
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _compute_factor_scores(
    price_data: dict[str, pd.DataFrame],
    fundamentals: dict[str, dict],
    as_of_date: str,
    spy_prices: pd.DataFrame | None,
    sector_map: dict[str, str] | None,
) -> pd.DataFrame:
    as_of_ts = pd.Timestamp(as_of_date)
    mom_df = build_momentum_factor(price_data, as_of_ts)
    qual_df = build_quality_factor(fundamentals)
    val_df = build_value_factor(fundamentals, sector_map)
    saf_df = build_safety_factor(price_data, as_of_ts, spy_prices)
    return build_v2_factor_scores(mom_df, qual_df, val_df, saf_df)


# ── Ticker record construction ────────────────────────────────────────────────

def _ticker_provenance(
    ticker: str,
    last_price_date: pd.Timestamp | None,
    has_fundamentals: bool,
    as_of_date: str,
    data_cutoff_at: str,
) -> list[dict]:
    """
    Build provenance entries for a ticker.

    last_price_date: actual last price observation on or before as_of_date.
    Must never be a future date — callers must filter to <= as_of_date first.
    """
    entries = []
    if last_price_date is not None:
        actual_date_str = last_price_date.strftime("%Y-%m-%d")
        entries.append(provenance_entry(
            "point_in_time",
            "yfinance_daily_prices",
            as_of_date=as_of_date,
            source_timestamp=actual_date_str,
            data_cutoff_at=actual_date_str,
            note="momentum and safety factors",
        ))
    else:
        entries.append(provenance_entry(
            "unavailable",
            "yfinance_daily_prices",
            note="no price rows on or before as_of_date",
        ))
    if has_fundamentals:
        entries.append(provenance_entry(
            "current_snapshot",
            "yfinance_info",
            source_timestamp=data_cutoff_at,
            data_cutoff_at=as_of_date,
            note="quality and value factors — NOT point-in-time",
        ))
    else:
        entries.append(provenance_entry(
            "unavailable",
            "yfinance_info",
            note="fundamentals not available for this ticker",
        ))
    return entries


def _build_ticker_records(
    scores_df: pd.DataFrame,
    price_data: dict[str, pd.DataFrame],
    fundamentals: dict[str, dict],
    sector_map: dict[str, str] | None,
    as_of_date: str,
    data_cutoff_at: str,
    selected_factor_only: list[str],
    selected_claude: list[str],
    price_last_dates: dict,
) -> list[dict]:
    """
    Build ticker records for the ledger.

    Raises RecordBuildError if any ticker record cannot be built.
    Never silently drops a ticker — fail-closed on any validation failure.
    """
    if scores_df.empty:
        return []

    # Assign rank by score_core_v2 (rank 1 = best)
    df = scores_df.copy()
    if "score_core_v2" in df.columns:
        df["_rank"] = (
            df["score_core_v2"]
            .rank(ascending=False, na_option="bottom", method="first")
            .astype(int)
        )
    else:
        df["_rank"] = len(df)

    records = []
    selected_fo_set = set(selected_factor_only)
    selected_cs_set = set(selected_claude)

    for _, row in df.iterrows():
        ticker = str(row["ticker"])
        last_price_date = price_last_dates.get(ticker)   # None if no valid rows
        has_fund = ticker in fundamentals and bool(fundamentals[ticker])

        strategies_selected = []
        if ticker in selected_fo_set:
            strategies_selected.append(_FACTOR_ONLY)
        if ticker in selected_cs_set:
            strategies_selected.append(_CLAUDE_SHADOW)

        factor_avail = {
            "momentum": bool(row.get("momentum_available", False)),
            "quality": bool(row.get("quality_available", False)),
            "value": bool(row.get("value_available", False)),
            "safety": bool(row.get("safety_available", False)),
        }

        def _score(col: str) -> float | None:
            v = row.get(col)
            return float(v) if _is_finite(v) else None

        composite = _score("score_core_v2")
        coverage = float(row.get("factor_coverage", 0.0))
        rank_val = int(row["_rank"])
        vsadj = bool(row.get("value_sector_adjusted", False))
        sector = sector_map.get(ticker) if sector_map else None

        # raw_factor_inputs: factor scores (0-100); None entries need unavailable reasons
        raw_inputs: dict[str, Any] = {}
        raw_reasons: dict[str, str] = {}
        for factor, score_col, avail_col in [
            ("momentum", "momentum_score", "momentum_available"),
            ("quality", "quality_score", "quality_available"),
            ("value", "value_score", "value_available"),
            ("safety", "safety_score", "safety_available"),
        ]:
            avail = bool(row.get(avail_col, False))
            s = row.get(score_col)
            if avail and _is_finite(s):
                raw_inputs[factor] = float(s)
            else:
                raw_inputs[factor] = None
                raw_reasons[factor] = "factor unavailable or score non-finite"

        provenance = _ticker_provenance(
            ticker, last_price_date, has_fund, as_of_date, data_cutoff_at
        )

        try:
            rec = make_ticker_record(
                ticker,
                raw_factor_inputs=raw_inputs,
                raw_factor_unavailable_reasons=raw_reasons,
                factor_availability=factor_avail,
                scores={
                    "momentum": raw_inputs.get("momentum"),
                    "quality": raw_inputs.get("quality"),
                    "value": raw_inputs.get("value"),
                    "safety": raw_inputs.get("safety"),
                    "composite": composite,
                },
                factor_coverage=coverage,
                rank=rank_val,
                excluded=False,
                exclusion_reason=None,
                selected_by_strategy=strategies_selected,
                sector=sector,
                value_sector_adjusted=vsadj,
                provenance=provenance,
            )
            records.append(rec)
        except Exception as exc:
            raise RecordBuildError(
                f"Cannot build ticker record for {ticker!r}: {exc}"
            ) from exc

    return records


# ── Data quality label ────────────────────────────────────────────────────────

def _data_quality_label(valid_count: int, total_count: int, stale_count: int) -> str:
    if total_count == 0:
        return "no_data"
    coverage = valid_count / total_count
    if stale_count > 0:
        return "degraded_stale"
    if coverage >= _DATA_QUALITY_OK_COVERAGE:
        return "ok"
    if coverage >= _DATA_QUALITY_DEGRADED_COVERAGE:
        return "degraded"
    return "poor"


# ── Claude validation helpers ─────────────────────────────────────────────────

def _is_genuinely_valid_claude(output: dict) -> bool:
    """
    Return True only when a validated Claude record is genuinely usable:
    1. provenance_valid is True
    2. At least one analysis field is not "unavailable"
    3. source_ids is non-empty

    Empty analyses and empty source lists must not count as valid.
    A valid record for one ticker must not be used to activate others.
    """
    if not output.get("provenance_valid"):
        return False
    all_unavailable = all(
        output.get(f) == "unavailable" for f in _CLAUDE_ANALYSIS_FIELDS
    )
    if all_unavailable:
        return False
    source_ids = output.get("source_ids")
    if not source_ids:
        return False
    return True


# ── Observation completion ────────────────────────────────────────────────────

def _advance_to_completed(observation_key: str) -> str:
    """
    Advance a CREATED or COLLECTING observation to COMPLETED.
    Used for crash recovery when get IDEMPOTENT_MATCH on an incomplete observation.
    Returns the final status string.
    """
    current = get_observation_status(observation_key)
    if current in ("COMPLETED", "FAILED_DATA", "FAILED_VALIDATION", "CANCELLED", "CONFLICT"):
        return current

    if current == "CREATED":
        transition_observation(observation_key, "COLLECTING")
    transition_observation(observation_key, "COMPLETED")
    return "COMPLETED"


# ── Main entry point ──────────────────────────────────────────────────────────

def run_shadow_observation(
    as_of_date: str,
    price_data: dict[str, pd.DataFrame],
    fundamentals: dict[str, dict],
    data_cutoff_at: str,
    spy_prices: pd.DataFrame | None = None,
    sector_map: dict[str, str] | None = None,
    claude_outputs: dict[str, dict] | None = None,
    metadata: dict | None = None,
    *,
    model_version: str = V2_MODEL_VERSION,
    model_config_hash: str | None = None,
    portfolio_version: str = V2_PORTFOLIO_VERSION,
    portfolio_config_hash: str | None = None,
    max_price_staleness_days: int = _DEFAULT_MAX_PRICE_STALENESS_DAYS,
) -> ShadowRunResult:
    """
    Run a daily V2B shadow observation.

    Accepted parameters:
        as_of_date:               Signal generation date ("YYYY-MM-DD"). Must be NYSE session.
        price_data:               ticker → DataFrame with Adj Close/Close and Volume columns.
        fundamentals:             ticker → yfinance .info dict.
        data_cutoff_at:          ISO 8601+tz timestamp when data was retrieved. Must not be future.
        spy_prices:               SPY daily prices for beta calculation (optional).
        sector_map:               ticker → sector string for sector-relative value (optional).
        claude_outputs:           ticker → raw Claude shadow output dict (optional).
                                  None means Claude was not collected this run (not_collected).
        metadata:                 Caller-supplied observation context (optional).
        model_version:            V2 model version (default: quant_baseline_v2).
        model_config_hash:        64-char hex SHA-256 of model config. If omitted, loaded
                                  from versioning.py.
        portfolio_version:        V2 portfolio version (default: risk_managed_factor_v2).
        portfolio_config_hash:    64-char hex SHA-256 of portfolio config (optional).
        max_price_staleness_days: Max calendar days between last close and as_of_date.

    Safety invariants (enforced fail-closed):
    - _ORDER_CREATION_BLOCKED is always True
    - No V1 execution functions are called
    - No orders, fills, trades, cash, or positions are modified
    """
    # ── Safety ────────────────────────────────────────────────────────────────
    _assert_order_creation_blocked()

    # ── Config hashes ─────────────────────────────────────────────────────────
    if not model_config_hash:
        model_config_hash = get_model_config_hash(model_version)
    if not model_config_hash:
        return ShadowRunResult(
            status="FAILED_VALIDATION",
            observation_key=None,
            intended_execution_session=None,
            error=f"model_config_hash is required but could not be loaded for {model_version!r}",
        )

    if not portfolio_config_hash:
        portfolio_config_hash = get_portfolio_config_hash(portfolio_version) or ""

    # ── Session validation ─────────────────────────────────────────────────────
    # Raises SessionRejectedError — caller handles exit 0 for non-trading days
    intended_session = validate_session(as_of_date)

    # ── Data cutoff validation ─────────────────────────────────────────────────
    try:
        validate_data_cutoff(data_cutoff_at, as_of_date)
    except StaleDataError as exc:
        return ShadowRunResult(
            status="FAILED_DATA",
            observation_key=None,
            intended_execution_session=intended_session,
            error=str(exc),
        )

    # ── Ticker universe ────────────────────────────────────────────────────────
    all_tickers = sorted(set(list(price_data) + list(fundamentals)))
    if not all_tickers:
        return ShadowRunResult(
            status="FAILED_DATA",
            observation_key=None,
            intended_execution_session=intended_session,
            error="No tickers provided — cannot create shadow observation",
        )

    # ── Price classification (staleness + missing) ─────────────────────────────
    # Future price rows (index > as_of_date) are excluded from last-date computation.
    price_last_dates, stale_tickers, missing_price_tickers = _classify_price_tickers(
        price_data, as_of_date, max_price_staleness_days
    )
    tickers_with_price = {t for t in all_tickers if t in price_data}
    # Fail if every ticker with a price DataFrame is stale or has no valid rows
    if tickers_with_price and (stale_tickers | missing_price_tickers) >= tickers_with_price:
        return ShadowRunResult(
            status="FAILED_DATA",
            observation_key=None,
            intended_execution_session=intended_session,
            error=(
                f"All {len(tickers_with_price)} ticker(s) with price data are stale or "
                f"have no rows on or before {as_of_date}"
            ),
        )

    # ── Factor computation ────────────────────────────────────────────────────
    # Exclude stale and missing-price tickers from price-derived factor computation
    unusable_price = stale_tickers | missing_price_tickers
    clean_price = {t: df for t, df in price_data.items() if t not in unusable_price}
    scores_df = _compute_factor_scores(
        clean_price, fundamentals, as_of_date, spy_prices, sector_map
    )

    if scores_df.empty:
        return ShadowRunResult(
            status="FAILED_DATA",
            observation_key=None,
            intended_execution_session=intended_session,
            error="Factor computation produced no scored tickers",
        )

    # ── Strategy selection ────────────────────────────────────────────────────
    buy_top_n = V2_STRATEGIES[_FACTOR_ONLY].get("buy_top_n", 25)
    if "score_core_v2" in scores_df.columns:
        valid_scores = scores_df.dropna(subset=["score_core_v2"]).sort_values(
            "score_core_v2", ascending=False
        )
    else:
        valid_scores = scores_df.head(0)
    selected_factor_only = valid_scores["ticker"].head(buy_top_n).tolist()

    # ── Claude shadow validation ───────────────────────────────────────────────
    # claude_outputs=None → not collected this run (explicit, not "unavailable").
    # A valid Claude record for one ticker must NOT activate the strategy for other tickers.
    claude_shadow_status = "not_collected"
    validated_claude: dict[str, dict] = {}

    if claude_outputs is not None:
        claude_shadow_status = "collected"
        try:
            cutoff_norm = data_cutoff_at.strip().replace("Z", "+00:00")
            cutoff_utc = datetime.fromisoformat(cutoff_norm).astimezone(timezone.utc)
        except Exception:
            cutoff_utc = None

        for ticker, raw_output in claude_outputs.items():
            validated = validate_claude_shadow_output(raw_output)

            # Reject if provenance invalid
            if not validated.get("provenance_valid"):
                failures = validated.get("provenance_failures", [])
                validated_claude[ticker] = shadow_unavailable(
                    f"provenance_invalid: {'; '.join(str(f) for f in failures)}"
                )
                continue

            # Reject if Claude's data_cutoff_at postdates runner's cutoff
            # (Claude used data newer than our cutoff — not allowed)
            if cutoff_utc is not None:
                claude_cutoff_str = validated.get("data_cutoff_at")
                if claude_cutoff_str:
                    try:
                        claude_cutoff_utc = datetime.fromisoformat(
                            claude_cutoff_str.replace("Z", "+00:00")
                        ).astimezone(timezone.utc)
                        if claude_cutoff_utc > cutoff_utc:
                            validated_claude[ticker] = shadow_unavailable(
                                "claude_data_cutoff_after_runner_cutoff"
                            )
                            continue
                    except (ValueError, AttributeError):
                        pass

            validated_claude[ticker] = validated

    # Per-ticker genuine validity check: provenance valid + non-empty analysis + sources.
    # selected_claude is the intersection of factor-selected tickers and Claude-valid tickers.
    claude_ok_set = {
        t for t, v in validated_claude.items() if _is_genuinely_valid_claude(v)
    }
    claude_available = len(claude_ok_set) > 0
    selected_claude = [t for t in selected_factor_only if t in claude_ok_set]

    # ── Count statistics ──────────────────────────────────────────────────────
    scored_tickers = set(scores_df["ticker"].tolist()) if not scores_df.empty else set()
    total_count = len(all_tickers)
    valid_count = int(
        (scores_df["factor_coverage"] >= _MIN_FACTOR_COVERAGE).sum()
        if "factor_coverage" in scores_df.columns else 0
    )
    stale_count = len(stale_tickers)
    missing_count = len(set(all_tickers) - scored_tickers)
    excluded_count = 0
    signal_coverage = valid_count / total_count if total_count > 0 else 0.0
    dq_status = _data_quality_label(valid_count, total_count, stale_count)

    represents_all = (missing_count == 0 and stale_count == 0)

    # ── Build ticker records (fail-closed: any failure → FAILED_VALIDATION) ───
    try:
        ticker_records = _build_ticker_records(
            scores_df,
            price_data,
            fundamentals,
            sector_map,
            as_of_date,
            data_cutoff_at,
            selected_factor_only,
            selected_claude,
            price_last_dates,
        )
    except RecordBuildError as exc:
        return ShadowRunResult(
            status="FAILED_VALIDATION",
            observation_key=None,
            intended_execution_session=intended_session,
            error=str(exc),
        )

    # ── Cross-validate: all selected tickers must have records ─────────────────
    record_ticker_set = {r["ticker"] for r in ticker_records}
    missing_selected = [t for t in selected_factor_only if t not in record_ticker_set]
    if missing_selected:
        return ShadowRunResult(
            status="FAILED_VALIDATION",
            observation_key=None,
            intended_execution_session=intended_session,
            error=(
                f"Cross-validation failed: selected tickers not in ticker_records: "
                f"{missing_selected!r}"
            ),
        )

    # represents_all must be False if fewer records than scored tickers
    if len(ticker_records) != len(scores_df):
        represents_all = False

    # ── selected_tickers_per_strategy ─────────────────────────────────────────
    selected_per_strategy: dict[str, list[str]] = {_FACTOR_ONLY: selected_factor_only}
    if selected_claude:
        selected_per_strategy[_CLAUDE_SHADOW] = selected_claude

    # ── Status detail ─────────────────────────────────────────────────────────
    detail_parts = ["quant_observation_completed"]
    if claude_shadow_status == "not_collected":
        detail_parts.append("claude_shadow_not_collected")
    elif claude_available:
        detail_parts.append(f"claude_shadow_collected_{len(claude_ok_set)}_tickers")
    else:
        detail_parts.append("claude_shadow_collected_none_valid")
    status_detail = "|".join(detail_parts)

    # ── Observation metadata ──────────────────────────────────────────────────
    obs_metadata: dict[str, Any] = dict(metadata or {})
    obs_metadata["runner_version"] = "v2b_shadow_runner_v1"
    obs_metadata["as_of_date"] = as_of_date
    obs_metadata["data_cutoff_at"] = data_cutoff_at
    obs_metadata["portfolio_version"] = portfolio_version
    obs_metadata["portfolio_config_hash"] = portfolio_config_hash or ""
    obs_metadata["stale_tickers"] = sorted(stale_tickers)
    obs_metadata["claude_shadow"] = {
        "status": claude_shadow_status,
        "available": claude_available,
        "ok_ticker_count": len(claude_ok_set),
        "per_ticker": {t: v for t, v in validated_claude.items()},
    }

    # ── Create observation (idempotent) ───────────────────────────────────────
    try:
        event = create_observation(
            model_version=model_version,
            model_config_hash=model_config_hash,
            intended_execution_session=intended_session,
            universe_count=total_count,
            valid_ticker_count=valid_count,
            stale_ticker_count=stale_count,
            excluded_ticker_count=excluded_count,
            missing_ticker_count=missing_count,
            signal_coverage_rate=signal_coverage,
            selected_tickers_per_strategy=selected_per_strategy,
            data_quality_status=dq_status,
            ticker_records=ticker_records,
            ticker_records_represents_all_scored=represents_all,
            metadata=obs_metadata,
        )
    except ConflictError as exc:
        return ShadowRunResult(
            status="CONFLICT",
            observation_key=None,
            intended_execution_session=intended_session,
            quant_ticker_count=len(ticker_records),
            claude_available=claude_available,
            status_detail=status_detail,
            error=str(exc),
        )
    except (CorruptionError, Exception) as exc:
        return ShadowRunResult(
            status="FAILED_VALIDATION",
            observation_key=None,
            intended_execution_session=intended_session,
            status_detail=status_detail,
            error=f"Observation creation failed: {exc}",
        )

    obs_key = event["observation_key"]

    # ── Handle idempotent match (including crash recovery) ───────────────────
    if event["event_type"] == "IDEMPOTENT_MATCH":
        current_status = get_observation_status(obs_key)
        if current_status not in ("COMPLETED", "FAILED_DATA", "FAILED_VALIDATION",
                                   "CANCELLED", "CONFLICT"):
            # Crash recovery: observation exists but was not completed
            _advance_to_completed(obs_key)
            return ShadowRunResult(
                status="COMPLETED",
                observation_key=obs_key,
                intended_execution_session=intended_session,
                quant_ticker_count=len(ticker_records),
                claude_ticker_count=len(claude_ok_set),
                claude_available=claude_available,
                status_detail=status_detail,
            )
        return ShadowRunResult(
            status="IDEMPOTENT_MATCH",
            observation_key=obs_key,
            intended_execution_session=intended_session,
            quant_ticker_count=len(ticker_records),
            claude_ticker_count=len(claude_ok_set),
            claude_available=claude_available,
            status_detail=status_detail,
        )

    # ── Transition new observation to COMPLETED ───────────────────────────────
    try:
        transition_observation(obs_key, "COLLECTING")
        transition_observation(obs_key, "COMPLETED")
    except Exception as exc:
        try:
            transition_observation(obs_key, "FAILED_VALIDATION", note=str(exc))
        except Exception:
            pass
        return ShadowRunResult(
            status="FAILED_VALIDATION",
            observation_key=obs_key,
            intended_execution_session=intended_session,
            quant_ticker_count=len(ticker_records),
            claude_available=claude_available,
            status_detail=status_detail,
            error=str(exc),
        )

    return ShadowRunResult(
        status="COMPLETED",
        observation_key=obs_key,
        intended_execution_session=intended_session,
        quant_ticker_count=len(ticker_records),
        claude_ticker_count=len(claude_ok_set),
        claude_available=claude_available,
        status_detail=status_detail,
    )


# ── Telegram preview (V2 SHADOW — never sent automatically) ──────────────────

def format_shadow_preview(result: ShadowRunResult) -> str:
    """
    Format a labeled V2 SHADOW preview. NOT sent to production Telegram.
    Clearly marked to prevent confusion with V1 production messages.
    For logging or future manual inspection only.
    """
    lines = [
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        "🔬 V2 SHADOW — NOT A PRODUCTION SIGNAL",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        f"Status:  {result.status}",
        f"Session: {result.intended_execution_session}",
        f"Tickers: {result.quant_ticker_count}",
        f"Claude:  {'yes' if result.claude_available else 'no'} "
        f"({result.claude_ticker_count} ticker(s))",
    ]
    if result.status_detail:
        lines.append(f"Detail:  {result.status_detail}")
    if result.error:
        lines.append(f"Error:   {result.error}")
    if result.observation_key:
        lines.append(f"Key:     {result.observation_key[:16]}…")
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    lines.append("⚠  This is a shadow observation. No orders were created.")
    return "\n".join(lines)
