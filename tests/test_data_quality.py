"""Large real price moves must reach the analysis unchanged."""

import pandas as pd
import pytest

import modules.market_data as md


def _df(last_close, n=300):
    close = [100.0] * (n - 1) + [last_close]
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close,
                         "Volume": [1e6] * n}, index=pd.bdate_range(end="2026-12-14", periods=n))


@pytest.mark.parametrize("move", [0.30, -0.25, -0.50, -0.90])
def test_real_large_move_is_kept_and_only_flagged(move):
    df = _df(100.0 * (1 + move))
    out, report = md.run_data_quality_checks({"X": df})
    assert out["X"]["Close"].iloc[-1] == pytest.approx(100.0 * (1 + move))
    assert [f["ticker"] for f in report["price_flags"]] == ["X"]
    assert report["split_detected"] == []
