"""Small statistics helpers for the research scripts: bootstrap CIs, Holm, panel Diebold-Mariano."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from portfolio.significance import _block_bootstrap_indices

TRADING_DAYS = 252


def block_bootstrap_ci(returns: pd.Series, metric, n_boot: int = 2000, block: int = 20,
                       confidence: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """(point estimate, low, high) for any metric of a daily return series, by moving-block bootstrap.

    Blocks of ~a month keep volatility clustering inside each resample, which an i.i.d.
    bootstrap would break (and so understate the uncertainty).
    """
    values = returns.dropna().to_numpy()
    rng = np.random.RandomState(seed)
    point = metric(values)
    draws = [metric(values[_block_bootstrap_indices(len(values), block, rng)]) for _ in range(n_boot)]
    draws = np.asarray([d for d in draws if d is not None and np.isfinite(d)])
    alpha = (1 - confidence) / 2
    return float(point), float(np.quantile(draws, alpha)), float(np.quantile(draws, 1 - alpha))


def excess(r, risk_free_annual: float):
    """Daily returns over cash, for Sharpe and Sortino."""
    return np.asarray(r, dtype=float) - risk_free_annual / TRADING_DAYS


def cagr(r):
    growth = np.prod(1 + r)
    return growth ** (TRADING_DAYS / len(r)) - 1 if growth > 0 else -1.0


def volatility(r):
    return float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe(r):
    sd = np.std(r, ddof=1)
    return float(np.mean(r) / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def sortino(r):
    downside = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    return float(np.mean(r) / downside * np.sqrt(TRADING_DAYS)) if downside > 0 else np.nan


def max_drawdown(r):
    curve = np.cumprod(1 + r)
    return float(np.min(curve / np.maximum.accumulate(curve) - 1))


def calmar(r):
    mdd = max_drawdown(r)
    return cagr(r) / abs(mdd) if mdd < 0 else np.nan


def var95(r):
    return float(-np.quantile(r, 0.05))


def cvar95(r):
    cut = np.quantile(r, 0.05)
    return float(-np.mean(r[r <= cut]))


METRICS = {"CAGR": cagr, "Volatility": volatility, "Sharpe": sharpe, "Sortino": sortino,
           "Max drawdown": max_drawdown, "Calmar": calmar, "Daily VaR 95%": var95, "Daily CVaR 95%": cvar95}


def holm(p_values: dict) -> dict:
    """Holm-Bonferroni adjusted p-values (step-down, monotone), same keys as the input."""
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m, running, adjusted = len(ordered), 0.0, {}
    for rank, (key, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    return adjusted


def diebold_mariano(loss_diff: np.ndarray, h: int = 1) -> dict:
    """DM test on a loss differential series d_t = L(model) - L(benchmark), with the
    Harvey-Leybourne-Newbold small-sample correction and a Newey-West variance (lag h-1).

    Negative mean_diff means the model's loss is lower than the benchmark's.
    """
    d = np.asarray(loss_diff, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 8:
        return {"n": n, "mean_diff": float(np.mean(d)) if n else np.nan, "dm": np.nan, "p_value": np.nan}
    mean = d.mean()
    centred = d - mean
    variance = np.sum(centred ** 2) / n
    for lag in range(1, h):
        variance += 2 * (1 - lag / h) * np.sum(centred[lag:] * centred[:-lag]) / n
    if variance <= 0:
        return {"n": n, "mean_diff": float(mean), "dm": np.nan, "p_value": np.nan}
    dm = mean / np.sqrt(variance / n)
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    statistic = dm * correction
    p = 2 * stats.t.sf(abs(statistic), df=n - 1)
    return {"n": n, "mean_diff": float(mean), "dm": float(statistic), "p_value": float(p)}
