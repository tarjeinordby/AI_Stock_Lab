"""Missing data about a held stock is not a reason to sell it."""

import pandas as pd

from modules.correlation import filter_correlated_sells
from modules.risk import should_sell_position
from modules.scoring import STRATEGIES, make_strategy_candidates

CFG = next(iter(STRATEGIES.values()))
POS = {"avg_price": 100.0, "highest_price": 105.0, "last_price": 100.0, "buy_date": "2026-01-02",
       "buy_score": 80.0, "shares": 5.0}


def test_no_data_at_all_means_hold():
    assert should_sell_position("X", POS, None, CFG) == (False, "")


def test_price_without_analysis_means_hold():
    assert should_sell_position("X", POS, {"ticker": "X", "price": 101.0}, CFG) == (False, "")


def test_stop_loss_still_works_without_analysis():
    sell, reason = should_sell_position("X", POS, {"ticker": "X", "price": 50.0}, CFG)
    assert sell and reason.startswith("Stop-loss")


def test_weak_ranking_still_sells_when_the_data_exists():
    cand = {"ticker": "X", "price": 101.0, "above_sma200": True, "rank": 400, "strategy_score": 20.0}
    sell, reason = should_sell_position("X", POS, cand, CFG)
    assert sell and "ranking" in reason


def test_held_stock_ranked_below_the_list_keeps_its_real_rank():
    col = CFG["score_column"]
    df = pd.DataFrame({col: [float(400 - i) for i in range(400)]},
                      index=pd.Index([f"T{i}" for i in range(400)], name="ticker"))
    cands = make_strategy_candidates(df, "S", CFG, held={"T300", "GONE"})
    by = {c["ticker"]: c for c in cands}
    assert by["T300"]["rank"] == 301 and len(cands) == 151 and "GONE" not in by


def test_correlation_rule_needs_scores_for_both_stocks():
    pairs = [{"ticker_a": "A", "ticker_b": "B", "correlation": 0.95}]
    held = {"A": POS, "B": POS}
    assert filter_correlated_sells(held, {"A": {"strategy_score": 70}}, pairs) == []
    both = {"A": {"strategy_score": 70}, "B": {"strategy_score": 60}}
    assert filter_correlated_sells(held, both, pairs)[0]["sell_ticker"] == "B"
