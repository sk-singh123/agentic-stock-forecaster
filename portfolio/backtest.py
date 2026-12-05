"""
Walk-forward backtest of a PORTFOLIO CONSTRUCTION strategy — distinct from
forecasting/backtesting.py, which backtests individual FORECAST MODELS
(does NHITS predict AAPL's price accurately). This module backtests the
ALLOCATION decision itself: if you'd rebalanced using this method every
N days, historically, what would your equity curve have looked like.

============================================================================
IMPORTANT SCOPE LIMITATION — read before trusting max_sharpe results here
============================================================================
max_sharpe needs an expected-return estimate at EVERY historical rebalance
date. Getting that from the real forecasting pipeline (NHITS training +
the full 7-model suite) at every rebalance point across a multi-year
backtest would mean re-training NHITS potentially dozens of times — not
practical on consumer hardware, and not what this module does.

Instead, expected returns here come from TRAILING MOMENTUM (the mean
realized return over `expected_return_lookback_days` before each rebalance
date) — a standard, honest, always-computable-from-history proxy used
throughout quant research, but NOT the same thing as "the ensemble
forecast model." A backtest showing max_sharpe outperforming here is
evidence that mean-variance optimization on a momentum signal beats naive
allocation — it is NOT evidence that PortfolioEngine's forecast-driven
LIVE allocation (portfolio/engine.py, which uses the real NHITS/ARIMA/
ensemble forecasts) would perform the same way. Don't conflate the two.

min_variance and risk_parity have no such caveat — they only need
covariance, estimated the same way (trailing historical returns) both
here and in the live engine, so backtesting them here IS representative
of how they'd behave live.
============================================================================

No-leakage guarantee: at each rebalance decision (conceptually "as of the
close before the holding period begins"), only returns STRICTLY BEFORE
the holding period are used for covariance/momentum estimation. Applied
weights are then evaluated against the ACTUAL REALIZED returns of the
following holding period — see test_portfolio_backtest.py's
test_future_prices_do_not_affect_past_weights for a direct mechanical
check of this, not just a claim.

Return aggregation note: covariance/momentum use LOG returns (the
project-wide convention — see correlation/returns.py's docstring for why),
but portfolio-level P&L is aggregated from SIMPLE returns
(prices.pct_change()), because a portfolio's value is a linear combination
of its holdings' simple returns — log returns are only approximately
additive across assets, not exactly, and exactness matters for an equity
curve you're about to draw conclusions from.
"""

import logging

import numpy as np
import pandas as pd

from portfolio.optimizer import STRATEGIES
from risk.metrics import annualized_volatility, max_drawdown, sharpe_ratio

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252
METHODS_NEEDING_EXPECTED_RETURNS = {"max_sharpe"}


def _log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna(how="any")


def _simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how="any")


def walk_forward_backtest(
    prices: pd.DataFrame,
    method: str = "max_sharpe",
    rebalance_freq_days: int = 21,
    lookback_days: int = 252,
    expected_return_lookback_days: int = 60,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
    transaction_cost_bps: float = 10.0,
    risk_free_rate_annual: float = 0.0,
) -> dict:
    """
    prices: wide DataFrame, one column per symbol, no NaNs (raise rather
    than silently drop/forward-fill — a gap in price history is a data
    problem the caller should know about, not something to paper over
    inside a backtest).
    """
    if method not in STRATEGIES:
        raise ValueError(f"Unknown method '{method}'. Available: {sorted(STRATEGIES)}")
    if prices.isna().any().any():
        bad_symbols = list(prices.columns[prices.isna().any()])
        raise ValueError(
            f"prices contains NaN for {bad_symbols} — walk_forward_backtest requires complete, "
            f"aligned price history for every symbol (no IPO gaps, no missing days)."
        )

    symbols = list(prices.columns)
    log_ret = _log_returns(prices)
    simple_ret = _simple_returns(prices)
    dates = log_ret.index

    min_history_needed = max(lookback_days, expected_return_lookback_days if method in METHODS_NEEDING_EXPECTED_RETURNS else 0)
    if len(dates) <= min_history_needed:
        raise ValueError(
            f"Only {len(dates)} days of return history available, need more than {min_history_needed} "
            f"(lookback_days={lookback_days}) before the first rebalance is even possible."
        )

    equity = [1.0]
    equity_dates = [dates[min_history_needed - 1]]  # the day before the first holding period starts
    weights_history: dict = {}
    turnover_history: dict = {}
    prev_weights = pd.Series(0.0, index=symbols)

    start_idx = min_history_needed
    while start_idx < len(dates):
        rebalance_date = dates[start_idx]
        cov_window = log_ret.iloc[start_idx - lookback_days:start_idx]
        cov_matrix = cov_window.cov() * TRADING_DAYS_PER_YEAR

        if method == "equal_weight":
            weights = STRATEGIES[method](symbols)
        elif method in ("min_variance", "risk_parity"):
            weights = STRATEGIES[method](cov_matrix, max_weight=max_weight, min_weight=min_weight)
        else:  # max_sharpe
            momentum_window = log_ret.iloc[start_idx - expected_return_lookback_days:start_idx]
            expected_returns = momentum_window.mean() * TRADING_DAYS_PER_YEAR  # log returns annualize linearly
            weights = STRATEGIES[method](
                expected_returns, cov_matrix, risk_free_rate=risk_free_rate_annual,
                max_weight=max_weight, min_weight=min_weight,
            )

        # One-way turnover: half the sum of absolute weight changes — the
        # standard definition (buying 10% more of A while selling 10% of B
        # is "10% turnover," not 20%).
        turnover = float((weights - prev_weights).abs().sum() / 2)
        transaction_cost = turnover * (transaction_cost_bps / 10_000)

        holding_window = simple_ret.iloc[start_idx:start_idx + rebalance_freq_days]
        if holding_window.empty:
            break

        daily_portfolio_returns = (holding_window * weights).sum(axis=1)
        # Deduct the full transaction cost from the first day of the holding
        # period — a one-time drag paid at rebalance, not amortized across
        # the period (that would understate how much a frequent-rebalance
        # strategy actually gives up to costs).
        daily_portfolio_returns.iloc[0] -= transaction_cost

        for d, r in daily_portfolio_returns.items():
            equity.append(equity[-1] * (1 + r))
            equity_dates.append(d)

        weights_history[rebalance_date] = weights
        turnover_history[rebalance_date] = turnover
        prev_weights = weights
        start_idx += rebalance_freq_days

    equity_curve = pd.Series(equity, index=equity_dates)
    weights_df = pd.DataFrame(weights_history).T
    turnover_series = pd.Series(turnover_history)

    metrics = backtest_metrics(equity_curve, risk_free_rate_annual)
    metrics["avg_turnover_per_rebalance"] = float(turnover_series.mean()) if len(turnover_series) else 0.0
    metrics["n_rebalances"] = len(weights_history)
    metrics["total_transaction_cost_drag"] = float(
        (turnover_series * (transaction_cost_bps / 10_000)).sum()
    ) if len(turnover_series) else 0.0

    return {
        "method": method,
        "equity_curve": equity_curve,
        "weights_history": weights_df,
        "turnover_history": turnover_series,
        "metrics": metrics,
    }


def backtest_metrics(equity_curve: pd.Series, risk_free_rate_annual: float = 0.0) -> dict:
    if len(equity_curve) < 2:
        raise ValueError("Need at least 2 equity curve points to compute metrics")

    daily_returns = equity_curve.pct_change().dropna()
    n_days = len(equity_curve) - 1
    total_return = equity_curve.iloc[-1] / equity_curve.iloc[0] - 1
    years = n_days / TRADING_DAYS_PER_YEAR
    cagr = (equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1 / years) - 1 if years > 0 else None

    mdd = max_drawdown(equity_curve)
    calmar = (cagr / abs(mdd)) if (cagr is not None and abs(mdd) > 1e-9) else None

    return {
        "total_return": float(total_return),
        "cagr": float(cagr) if cagr is not None else None,
        "annualized_volatility": annualized_volatility(daily_returns),
        "sharpe_ratio": sharpe_ratio(daily_returns, risk_free_rate_annual),
        "max_drawdown": mdd,
        "calmar_ratio": float(calmar) if calmar is not None else None,
        "n_days": n_days,
    }


def compare_to_equal_weight(prices: pd.DataFrame, method: str, **kwargs) -> dict:
    """Run `method` and equal_weight over the IDENTICAL rebalance schedule
    and date range, so any performance difference reflects the allocation
    method, not a mismatched comparison period. Section-32-style "did this
    actually beat the naive baseline" check — reports the real numbers
    either way, doesn't assume the fancier method wins."""
    if method == "equal_weight":
        raise ValueError("method must be something other than 'equal_weight' to compare against it")

    strategy_result = walk_forward_backtest(prices, method=method, **kwargs)
    baseline_kwargs = {k: v for k, v in kwargs.items() if k not in ("max_weight", "min_weight")}
    baseline_result = walk_forward_backtest(prices, method="equal_weight", **baseline_kwargs)

    return {
        "strategy": strategy_result,
        "baseline": baseline_result,
        "outperformance_cagr": (
            strategy_result["metrics"]["cagr"] - baseline_result["metrics"]["cagr"]
            if strategy_result["metrics"]["cagr"] is not None and baseline_result["metrics"]["cagr"] is not None
            else None
        ),
        "outperformance_sharpe": (
            strategy_result["metrics"]["sharpe_ratio"] - baseline_result["metrics"]["sharpe_ratio"]
            if strategy_result["metrics"]["sharpe_ratio"] is not None and baseline_result["metrics"]["sharpe_ratio"] is not None
            else None
        ),
    }