import numpy as np
import pandas as pd
import pytest

from portfolio.backtest import backtest_metrics, compare_to_equal_weight, walk_forward_backtest


def _synthetic_prices(n_days=400, n_symbols=3, seed=0, drift=0.0003, vol=0.015):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2023-01-01", periods=n_days)
    data = {}
    for i in range(n_symbols):
        # give each symbol a slightly different drift/vol so strategies have
        # something real to differentiate between, instead of n identical assets
        returns = rng.normal(drift * (1 + i * 0.3), vol * (1 + i * 0.5), n_days)
        data[f"SYM{i}"] = 100 * np.exp(np.cumsum(returns))
    return pd.DataFrame(data, index=dates)


# --- no-leakage: the actual mechanical proof, not just a docstring claim ---

def test_future_prices_do_not_affect_past_weights():
    prices = _synthetic_prices(n_days=400, seed=42)

    result_full = walk_forward_backtest(prices, method="min_variance", rebalance_freq_days=21, lookback_days=100)

    # Truncate the price history to end right after the SECOND rebalance's
    # holding period starts, then re-run. If there's no leakage, the FIRST
    # rebalance's weights must be identical in both runs — nothing that
    # happens after a rebalance date can influence the decision made AT
    # that date.
    first_rebalance_date = result_full["weights_history"].index[0]
    cutoff_idx = prices.index.get_loc(first_rebalance_date) + 30  # a bit past the first rebalance
    truncated_prices = prices.iloc[:cutoff_idx]

    result_truncated = walk_forward_backtest(truncated_prices, method="min_variance", rebalance_freq_days=21, lookback_days=100)

    w_full = result_full["weights_history"].loc[first_rebalance_date]
    w_truncated = result_truncated["weights_history"].loc[first_rebalance_date]
    pd.testing.assert_series_equal(w_full, w_truncated, check_names=False)


def test_future_prices_do_not_affect_max_sharpe_weights_either():
    # Same proof, for the strategy that also depends on a momentum signal —
    # the momentum window must respect the same no-leakage boundary as covariance.
    prices = _synthetic_prices(n_days=400, seed=7)
    result_full = walk_forward_backtest(prices, method="max_sharpe", rebalance_freq_days=21, lookback_days=100, expected_return_lookback_days=60)

    first_rebalance_date = result_full["weights_history"].index[0]
    cutoff_idx = prices.index.get_loc(first_rebalance_date) + 30
    truncated_prices = prices.iloc[:cutoff_idx]
    result_truncated = walk_forward_backtest(truncated_prices, method="max_sharpe", rebalance_freq_days=21, lookback_days=100, expected_return_lookback_days=60)

    w_full = result_full["weights_history"].loc[first_rebalance_date]
    w_truncated = result_truncated["weights_history"].loc[first_rebalance_date]
    pd.testing.assert_series_equal(w_full, w_truncated, check_names=False, atol=1e-8)


# --- transaction costs actually reduce the equity curve ---

def test_transaction_costs_reduce_equity_curve():
    prices = _synthetic_prices(n_days=400, seed=1)
    no_cost = walk_forward_backtest(prices, method="max_sharpe", rebalance_freq_days=21, transaction_cost_bps=0.0)
    with_cost = walk_forward_backtest(prices, method="max_sharpe", rebalance_freq_days=21, transaction_cost_bps=100.0)  # 1% per rebalance, deliberately large

    assert with_cost["equity_curve"].iloc[-1] < no_cost["equity_curve"].iloc[-1]
    assert with_cost["metrics"]["total_transaction_cost_drag"] > 0


def test_equal_weight_has_lower_turnover_than_a_reactive_strategy():
    # equal_weight recomputes to the SAME 1/N weights every rebalance (no
    # turnover after the first), whereas max_sharpe reacts to a shifting
    # momentum signal and should turn over more on average.
    prices = _synthetic_prices(n_days=500, seed=3)
    ew = walk_forward_backtest(prices, method="equal_weight", rebalance_freq_days=21)
    ms = walk_forward_backtest(prices, method="max_sharpe", rebalance_freq_days=21)

    # equal_weight's turnover after the first rebalance should be ~0 (same weights every time)
    assert ew["turnover_history"].iloc[1:].abs().max() < 1e-6
    assert ms["metrics"]["avg_turnover_per_rebalance"] > ew["metrics"]["avg_turnover_per_rebalance"]


# --- backtest_metrics correctness on hand-checkable synthetic curves ---

def test_cagr_on_constant_daily_return():
    # A curve that grows by exactly 0.1% every day for 252 days (1 year)
    # should have CAGR matching (1.001)^252 - 1 exactly.
    equity = pd.Series([1.001**i for i in range(253)], index=pd.bdate_range("2023-01-01", periods=253))
    metrics = backtest_metrics(equity)
    expected_cagr = 1.001**252 - 1
    assert metrics["cagr"] == pytest.approx(expected_cagr, rel=1e-6)


def test_max_drawdown_on_known_curve():
    # Equity goes 1.0 -> 1.2 -> 0.6 -> 0.9: the drawdown from the 1.2 peak
    # to the 0.6 trough is exactly -50%.
    equity = pd.Series([1.0, 1.2, 0.6, 0.9], index=pd.bdate_range("2023-01-01", periods=4))
    metrics = backtest_metrics(equity)
    assert metrics["max_drawdown"] == pytest.approx(-0.5)


def test_metrics_require_at_least_two_points():
    with pytest.raises(ValueError, match="at least 2"):
        backtest_metrics(pd.Series([1.0]))


# --- input validation ---

def test_nan_prices_raise_clear_error():
    prices = _synthetic_prices(n_days=100)
    prices.iloc[10, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        walk_forward_backtest(prices)


def test_unknown_method_raises():
    prices = _synthetic_prices(n_days=400)
    with pytest.raises(ValueError, match="Unknown method"):
        walk_forward_backtest(prices, method="not_a_strategy")


def test_insufficient_history_raises():
    prices = _synthetic_prices(n_days=50)  # far less than default lookback_days=252
    with pytest.raises(ValueError, match="Only .* days of return history"):
        walk_forward_backtest(prices, lookback_days=252)


# --- compare_to_equal_weight runs both over the identical schedule ---

def test_compare_to_equal_weight_uses_same_dates_for_both():
    prices = _synthetic_prices(n_days=400, seed=9)
    comparison = compare_to_equal_weight(prices, method="min_variance", rebalance_freq_days=21)
    strategy_dates = comparison["strategy"]["weights_history"].index
    baseline_dates = comparison["baseline"]["weights_history"].index
    pd.testing.assert_index_equal(strategy_dates, baseline_dates)
    assert comparison["outperformance_cagr"] is not None


def test_compare_to_equal_weight_rejects_equal_weight_as_the_method():
    prices = _synthetic_prices(n_days=400)
    with pytest.raises(ValueError, match="other than 'equal_weight'"):
        compare_to_equal_weight(prices, method="equal_weight")