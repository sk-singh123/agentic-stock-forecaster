"""
Pure risk metric calculations. No DB, no network — pd.Series/np.ndarray in,
float (or None when undefined) out. Following the same convention as
financial_metrics/formulas.py: undefined cases return None explicitly,
never a silently wrong inf/nan.
"""

import numpy as np
import pandas as pd


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Daily return std, scaled to an annual basis by sqrt(periods_per_year)."""
    return float(returns.std() * np.sqrt(periods_per_year))


def max_drawdown(prices: pd.Series) -> float:
    """Largest peak-to-trough decline, as a negative fraction (e.g. -0.35 = a 35% drawdown)."""
    running_max = prices.cummax()
    drawdown = (prices - running_max) / running_max
    return float(drawdown.min())


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Historical Value at Risk, as a POSITIVE fraction (0.03 = a potential 3% loss)
    at the given confidence level. E.g. 95% VaR of 0.03 means: historically,
    daily loss exceeded 3% only about 5% of the time.
    """
    alpha = 1 - confidence
    var_return = np.percentile(returns, alpha * 100)  # typically negative
    return float(-var_return)


def historical_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Conditional VaR / Expected Shortfall: the AVERAGE loss in the worst
    (1-confidence) tail — more informative about tail severity than VaR alone,
    since VaR only marks the threshold, not how bad things get beyond it.
    Positive fraction, same sign convention as historical_var.
    """
    alpha = 1 - confidence
    threshold = np.percentile(returns, alpha * 100)
    tail = returns[returns <= threshold]
    if len(tail) == 0:
        return float(-threshold)
    return float(-tail.mean())


def sharpe_ratio(returns: pd.Series, risk_free_rate_annual: float = 0.0, periods_per_year: int = 252) -> float | None:
    """Excess return per unit of volatility, annualized. None if volatility is effectively zero
    (undefined, not infinite) — uses a small tolerance rather than exact-zero comparison, since
    floating-point std() on a "constant" series is rarely exactly 0.0 (e.g. 1e-18, not 0)."""
    daily_rf = risk_free_rate_annual / periods_per_year
    excess = returns - daily_rf
    std = excess.std()
    if std < 1e-12:
        return None
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def beta(stock_returns: pd.Series, benchmark_returns: pd.Series) -> float | None:
    """Systematic risk relative to a benchmark. None if fewer than 2 overlapping
    observations, or the benchmark has ~zero variance (both make beta undefined).
    Uses a small tolerance rather than exact-zero comparison — see sharpe_ratio's
    docstring for why exact float equality to 0 is unreliable here."""
    aligned = pd.concat([stock_returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        return None
    stock_col, bench_col = aligned.iloc[:, 0], aligned.iloc[:, 1]
    benchmark_var = bench_col.var()
    if benchmark_var < 1e-12:
        return None
    covariance = stock_col.cov(bench_col)
    return float(covariance / benchmark_var)


def average_pairwise_correlation(corr_matrix: pd.DataFrame) -> float | None:
    """Mean of the upper-triangle (off-diagonal) correlations — a portfolio
    concentration signal. None for fewer than 2 symbols (no pairs exist),
    or if every pair's correlation is genuinely unknown (all-NaN) rather
    than returning a bare NaN float that callers might mistake for a
    computed, meaningful "not a number" result."""
    n = corr_matrix.shape[0]
    if n < 2:
        return None
    mask = np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    values = corr_matrix.to_numpy()[mask]
    if len(values) == 0 or np.all(np.isnan(values)):
        return None
    return float(np.nanmean(values))