import numpy as np
import pandas as pd
import pytest

from risk import metrics


def test_annualized_volatility_matches_manual_formula():
    returns = pd.Series([0.01, -0.02, 0.015, -0.005, 0.02])
    expected = returns.std() * np.sqrt(252)
    assert metrics.annualized_volatility(returns) == pytest.approx(expected)


def test_max_drawdown_known_series():
    # Peak at 120, trough at 90 -> drawdown of (90-120)/120 = -0.25
    prices = pd.Series([100.0, 120.0, 90.0, 110.0])
    assert metrics.max_drawdown(prices) == pytest.approx(-0.25)


def test_max_drawdown_is_zero_for_monotonically_increasing_prices():
    prices = pd.Series([100.0, 105.0, 110.0, 120.0])
    assert metrics.max_drawdown(prices) == pytest.approx(0.0)


def test_historical_var_matches_percentile_with_correct_sign():
    returns = pd.Series([-0.10, -0.08, -0.05, -0.02, 0.00, 0.01, 0.02, 0.03, 0.05, 0.08])
    expected = -np.percentile(returns.to_numpy(), 10)  # confidence=0.90 -> alpha=0.10
    assert metrics.historical_var(returns, confidence=0.90) == pytest.approx(expected)


def test_historical_var_is_positive_for_typical_return_series():
    returns = pd.Series(np.random.RandomState(0).normal(0, 0.02, 500))
    assert metrics.historical_var(returns, confidence=0.95) > 0


def test_historical_cvar_is_at_least_as_large_as_var():
    """CVaR (average of the tail) must be >= VaR (the tail's boundary) — the whole point of CVaR
    is capturing that the tail can be worse than the threshold alone suggests."""
    returns = pd.Series(np.random.RandomState(1).normal(0, 0.02, 500))
    var = metrics.historical_var(returns, confidence=0.95)
    cvar = metrics.historical_cvar(returns, confidence=0.95)
    assert cvar >= var


def test_sharpe_ratio_matches_manual_formula():
    returns = pd.Series([0.01, 0.02, -0.005, 0.015, 0.01])
    daily_rf = 0.0
    excess = returns - daily_rf
    expected = excess.mean() / excess.std() * np.sqrt(252)
    assert metrics.sharpe_ratio(returns, risk_free_rate_annual=0.0) == pytest.approx(expected)


def test_sharpe_ratio_returns_none_for_constant_returns():
    returns = pd.Series([0.01] * 10)  # zero std -> undefined, not infinite
    assert metrics.sharpe_ratio(returns) is None


def test_beta_is_exactly_2_for_perfectly_2x_leveraged_returns():
    rng = np.random.RandomState(2)
    benchmark_returns = pd.Series(rng.normal(0, 0.01, 100))
    stock_returns = benchmark_returns * 2  # exact linear relationship, no noise

    result = metrics.beta(stock_returns, benchmark_returns)
    assert result == pytest.approx(2.0, abs=1e-9)


def test_beta_returns_none_for_zero_variance_benchmark():
    stock_returns = pd.Series([0.01, 0.02, -0.01, 0.03])
    benchmark_returns = pd.Series([0.005, 0.005, 0.005, 0.005])  # constant -> zero variance
    assert metrics.beta(stock_returns, benchmark_returns) is None


def test_beta_returns_none_for_insufficient_overlap():
    stock_returns = pd.Series([0.01], index=[pd.Timestamp("2026-01-01")])
    benchmark_returns = pd.Series([0.02], index=[pd.Timestamp("2026-01-02")])  # no overlapping dates
    assert metrics.beta(stock_returns, benchmark_returns) is None


def test_average_pairwise_correlation_known_matrix():
    matrix = pd.DataFrame(
        [[1.0, 0.5, 0.3], [0.5, 1.0, 0.2], [0.3, 0.2, 1.0]],
        index=["A", "B", "C"], columns=["A", "B", "C"],
    )
    expected = (0.5 + 0.3 + 0.2) / 3
    assert metrics.average_pairwise_correlation(matrix) == pytest.approx(expected)


def test_average_pairwise_correlation_none_for_single_symbol():
    matrix = pd.DataFrame([[1.0]], index=["A"], columns=["A"])
    assert metrics.average_pairwise_correlation(matrix) is None