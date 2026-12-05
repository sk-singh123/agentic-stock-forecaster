"""
Portfolio-level metrics for a set of weights. Pure functions, same
convention as risk/metrics.py: undefined cases return None explicitly.
"""

import numpy as np
import pandas as pd


def portfolio_expected_return(weights: pd.Series, expected_returns: pd.Series) -> float:
    aligned_returns = expected_returns.reindex(weights.index)
    if aligned_returns.isna().any():
        missing = list(aligned_returns[aligned_returns.isna()].index)
        raise ValueError(f"expected_returns missing for symbols in weights: {missing}")
    return float((weights * aligned_returns).sum())


def portfolio_volatility(weights: pd.Series, cov_matrix: pd.DataFrame) -> float:
    aligned_cov = cov_matrix.reindex(index=weights.index, columns=weights.index)
    if aligned_cov.isna().any().any():
        raise ValueError("cov_matrix missing entries for one or more symbols in weights")
    w = weights.to_numpy()
    cov = aligned_cov.to_numpy()
    variance = w @ cov @ w
    return float(np.sqrt(max(variance, 0.0)))  # guard against a tiny negative from float error


def portfolio_sharpe(
    weights: pd.Series, expected_returns: pd.Series, cov_matrix: pd.DataFrame, risk_free_rate: float = 0.0
) -> float | None:
    vol = portfolio_volatility(weights, cov_matrix)
    if vol < 1e-12:
        return None  # undefined for a (near-)zero-variance portfolio, same convention as risk/metrics.py::sharpe_ratio
    ret = portfolio_expected_return(weights, expected_returns)
    return float((ret - risk_free_rate) / vol)


def weight_concentration_hhi(weights: pd.Series) -> float:
    """Herfindahl-Hirschman Index of the WEIGHTS themselves (sum of squared
    weights) — a measure of how concentrated the portfolio's capital
    allocation is, from 1/N (perfectly diversified, equal weight) to 1.0
    (fully concentrated in one symbol).

    This is a DIFFERENT concept from RiskEngine.compute_portfolio_concentration
    (risk/engine.py), which measures average pairwise price CORRELATION
    across a shortlist — that one answers "how much do these symbols move
    together," this one answers "how much of my capital sits in one place."
    A portfolio can be well-diversified by weight (low HHI here) while
    still holding highly correlated symbols (high value from the risk
    engine's version), or vice versa — they're not substitutes for each other.
    """
    if weights.empty:
        raise ValueError("weight_concentration_hhi requires at least one weight")
    return float((weights**2).sum())


def risk_contributions(weights: pd.Series, cov_matrix: pd.DataFrame) -> pd.Series:
    """Each symbol's share of total portfolio VARIANCE (sums to 1.0 across
    symbols) — this is what risk_parity's optimizer is actually trying to
    equalize, and is useful for explaining/auditing any allocation, not
    just risk-parity ones, since "which symbol is driving my risk" is a
    reasonable question for a max_sharpe or min_variance portfolio too."""
    aligned_cov = cov_matrix.reindex(index=weights.index, columns=weights.index)
    w = weights.to_numpy()
    cov = aligned_cov.to_numpy()
    port_var = w @ cov @ w
    if port_var < 1e-18:
        # No risk to attribute — split evenly rather than dividing by ~zero.
        return pd.Series(1.0 / len(weights), index=weights.index)
    marginal_contrib = cov @ w
    contrib = w * marginal_contrib / port_var
    return pd.Series(contrib, index=weights.index)