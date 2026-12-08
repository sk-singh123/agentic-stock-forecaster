"""
Portfolio construction: turns per-symbol expected returns + a covariance
matrix into position weights. Pure functions — no DB, no network — same
convention as risk/metrics.py and financial_metrics/formulas.py.

Every strategy here is long-only (weights in [min_weight, max_weight],
summing to 1) and solved with scipy.optimize.minimize (SLSQP), the
standard approach for small-N mean-variance problems. This project does
not implement margin/leverage or short-selling — extending to long-short
would mean revisiting the bounds and the interpretation of "weight" (a
short position's risk contribution has a different sign), not just
loosening a constraint, so it's deliberately out of scope here rather
than half-supported.

Every strategy returns a pd.Series of weights indexed by symbol,
summing to 1.0 (up to floating point tolerance), so callers can always
treat the return value the same way regardless of which method ran.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

DEFAULT_MAX_WEIGHT = 1.0
DEFAULT_MIN_WEIGHT = 0.0


def _validate_weight_bounds(n: int, max_weight: float, min_weight: float) -> None:
    if n < 1 or not np.isfinite([max_weight, min_weight]).all():
        raise ValueError("Require at least one asset and finite weight bounds")
    if min_weight < 0:
        raise ValueError(f"min_weight must be >= 0 (long-only); got {min_weight}")
    if max_weight > 1:
        raise ValueError(f"max_weight must be <= 1; got {max_weight}")
    if min_weight > max_weight:
        raise ValueError(f"min_weight ({min_weight}) cannot exceed max_weight ({max_weight})")
    if n * max_weight < 1 - 1e-9:
        raise ValueError(
            f"Infeasible: {n} assets at max_weight={max_weight} can sum to at most "
            f"{n * max_weight:.3f}, which is less than 1.0. Raise max_weight or add symbols."
        )
    if n * min_weight > 1 + 1e-9:
        raise ValueError(
            f"Infeasible: {n} assets at min_weight={min_weight} already sum to "
            f"{n * min_weight:.3f}, which exceeds 1.0. Lower min_weight or add symbols."
        )


def equal_weight(symbols: list[str]) -> pd.Series:
    """1/N for every symbol. The standard naive baseline — every other
    strategy here should be judged against whether it actually beats this,
    not assumed to be better by construction."""
    if not symbols:
        return pd.Series(dtype=float)
    n = len(symbols)
    return pd.Series(1.0 / n, index=symbols)


def min_variance(
    cov_matrix: pd.DataFrame, max_weight: float = DEFAULT_MAX_WEIGHT, min_weight: float = DEFAULT_MIN_WEIGHT
) -> pd.Series:
    """The long-only portfolio with the lowest possible variance, ignoring
    expected return entirely. Genuinely useful as a defensive allocation —
    doesn't require trusting any return forecast, only the covariance
    structure (which is estimated from realized history, not predicted)."""
    symbols = list(cov_matrix.columns)
    n = len(symbols)
    _validate_weight_bounds(n, max_weight, min_weight)
    if n == 1:
        return pd.Series([1.0], index=symbols)

    cov = cov_matrix.to_numpy()

    def objective(w):
        return w @ cov @ w

    result = _solve(objective, n, max_weight, min_weight)
    return pd.Series(result, index=symbols)


def max_sharpe(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.0,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    min_weight: float = DEFAULT_MIN_WEIGHT,
) -> pd.Series:
    """Maximizes (portfolio return - risk_free_rate) / portfolio volatility.
    This is the strategy most directly dependent on the QUALITY of
    expected_returns — feed it noisy or wrong forecasts and it will
    confidently produce a bad portfolio. Unlike min_variance, this
    strategy's output is only as trustworthy as its return inputs.

    If no allowed portfolio is expected to beat the risk-free rate, every Sharpe
    ratio is negative and "maximizing" it would pick the MOST volatile portfolio,
    because dividing a loss by more risk makes it look smaller. In that case this
    returns the minimum-variance portfolio instead."""
    symbols = list(expected_returns.index)
    if list(cov_matrix.columns) != symbols or list(cov_matrix.index) != symbols:
        raise ValueError("expected_returns and cov_matrix must share the same symbol order")
    n = len(symbols)
    _validate_weight_bounds(n, max_weight, min_weight)
    if n == 1:
        return pd.Series([1.0], index=symbols)

    mu = expected_returns.to_numpy()
    cov = cov_matrix.to_numpy()
    if _highest_return_weights(mu, max_weight, min_weight) @ mu <= risk_free_rate:
        return min_variance(cov_matrix, max_weight, min_weight)

    def neg_sharpe(w):
        port_return = w @ mu
        port_vol = np.sqrt(w @ cov @ w)
        if port_vol < 1e-12:
            # A (near-)zero-variance portfolio: Sharpe is undefined via division,
            # but there's nothing to actually optimize either — treat as neutral
            # rather than blowing up with a divide-by-zero.
            return 0.0
        return -(port_return - risk_free_rate) / port_vol

    result = _solve(neg_sharpe, n, max_weight, min_weight)
    return pd.Series(result, index=symbols)


def risk_parity(
    cov_matrix: pd.DataFrame, max_weight: float = DEFAULT_MAX_WEIGHT, min_weight: float = DEFAULT_MIN_WEIGHT
) -> pd.Series:
    """Each asset contributes equally to total portfolio risk (not equal
    dollar weight — a volatile asset gets a SMALLER weight so its risk
    contribution matches a calmer asset's larger weight). Solved by
    minimizing the spread between assets' risk contributions, which is
    the standard formulation since risk parity has no closed-form
    solution for N>2 assets in general."""
    symbols = list(cov_matrix.columns)
    n = len(symbols)
    _validate_weight_bounds(n, max_weight, min_weight)
    if n == 1:
        return pd.Series([1.0], index=symbols)

    cov = cov_matrix.to_numpy()

    def objective(w):
        port_var = w @ cov @ w
        if port_var < 1e-18:
            return 0.0
        marginal_contrib = cov @ w
        risk_contrib = w * marginal_contrib  # each asset's contribution to variance
        target = port_var / n  # equal share, in variance units
        return float(np.sum((risk_contrib - target) ** 2))

    result = _solve(objective, n, max_weight, min_weight, x0=np.full(n, 1.0 / n))
    return pd.Series(result, index=symbols)


def min_cvar(
    scenarios: np.ndarray,
    symbols: list[str],
    alpha: float = 0.05,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    expected_returns: pd.Series | None = None,
    cvar_limit: float | None = None,
) -> pd.Series:
    """The long-only portfolio with the smallest CVaR (average loss in the worst `alpha` of scenarios),
    as a linear program (Rockafellar & Uryasev, 2000).

    `scenarios` is (days, stocks) one-day returns. risk.ewma_evt_var.filtered_scenarios() gives past days
    rescaled to today's volatility, so the CVaR here is the filtered historical expected shortfall.

    With `expected_returns` and `cvar_limit`, maximizes expected return subject to CVaR <= cvar_limit instead.
    """
    from scipy.optimize import linprog

    scenarios = np.asarray(scenarios, dtype=float)
    days, n = scenarios.shape
    if n != len(symbols) or not np.isfinite(scenarios).all():
        raise ValueError("scenarios must be finite, with one column per symbol")
    if not 0 < alpha < 1 or days * alpha < 5:
        raise ValueError(f"{days} scenarios leave fewer than 5 in the worst {alpha:.1%}; too few to estimate CVaR")
    if (cvar_limit is None) != (expected_returns is None):
        raise ValueError("give expected_returns and cvar_limit together, or neither")
    _validate_weight_bounds(n, max_weight, min_weight)

    # Variables: n weights, the VaR level v, and each day's loss beyond v.
    cvar = np.r_[np.zeros(n), 1.0, np.full(days, 1 / (alpha * days))]
    a_ub = np.hstack([-scenarios, -np.ones((days, 1)), -np.eye(days)])
    b_ub = np.zeros(days)
    objective = cvar
    if cvar_limit is not None:
        a_ub, b_ub = np.vstack([a_ub, cvar]), np.r_[b_ub, cvar_limit]
        objective = np.r_[-expected_returns.reindex(symbols).to_numpy(dtype=float), np.zeros(1 + days)]
    result = linprog(objective, A_ub=a_ub, b_ub=b_ub, A_eq=np.r_[np.ones(n), np.zeros(1 + days)].reshape(1, -1), b_eq=[1.0],
                     bounds=[(min_weight, max_weight)] * n + [(None, None)] + [(0, None)] * days, method="highs")
    if not result.success:
        raise RuntimeError(f"CVaR optimization failed: {result.message}")
    weights = np.clip(result.x[:n], min_weight, max_weight)
    return pd.Series(weights / weights.sum(), index=symbols)


def ledoit_wolf_covariance(returns: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    """Annualized covariance, shrunk towards a scaled identity matrix (Ledoit & Wolf, 2004).

    With a year of data on a dozen stocks the sample covariance is noisy, and an optimizer loads up
    on exactly the pairs it got most wrong. Shrinkage pulls those extremes back, by an amount
    estimated from the data itself.
    """
    from sklearn.covariance import ledoit_wolf

    clean = returns.dropna()
    if len(clean) < 2:
        raise ValueError("need at least 2 complete rows of returns to estimate a covariance")
    cov, shrinkage = ledoit_wolf(clean.to_numpy())
    out = pd.DataFrame(cov * periods_per_year, index=returns.columns, columns=returns.columns)
    out.attrs["shrinkage"] = float(shrinkage)
    return out


def efficient_frontier(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    n_points: int = 20,
    risk_free_rate: float = 0.0,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    min_weight: float = DEFAULT_MIN_WEIGHT,
) -> pd.DataFrame:
    """Lowest-volatility long-only portfolio at each of `n_points` target returns, from the
    minimum-variance portfolio up to the highest return the weight limits allow.

    Columns: expected_return, volatility, sharpe, then one weight per symbol.
    """
    symbols = list(expected_returns.index)
    if list(cov_matrix.columns) != symbols or list(cov_matrix.index) != symbols:
        raise ValueError("expected_returns and cov_matrix must share the same symbol order")
    n = len(symbols)
    _validate_weight_bounds(n, max_weight, min_weight)
    mu, cov = expected_returns.to_numpy(dtype=float), cov_matrix.to_numpy(dtype=float)

    start = min_variance(cov_matrix, max_weight, min_weight).to_numpy()
    top = _highest_return_weights(mu, max_weight, min_weight)

    rows, guess = [], start
    for target in np.linspace(start @ mu, top @ mu, n_points):
        if abs(target - start @ mu) < 1e-12:
            w = start
        elif abs(target - top @ mu) < 1e-12:
            w = top
        else:
            w = _solve(lambda w: w @ cov @ w, n, max_weight, min_weight, x0=guess,
                       extra={"type": "eq", "fun": lambda w, t=target: w @ mu - t})
        guess = w
        vol = float(np.sqrt(w @ cov @ w))
        rows.append([w @ mu, vol, (w @ mu - risk_free_rate) / vol if vol > 1e-12 else np.nan, *w])
    return pd.DataFrame(rows, columns=["expected_return", "volatility", "sharpe", *symbols])


def _highest_return_weights(mu: np.ndarray, max_weight: float, min_weight: float) -> np.ndarray:
    """The allowed portfolio with the highest expected return: best stocks at their cap, the rest at the floor."""
    weights, spare = np.full(len(mu), min_weight, dtype=float), 1.0 - len(mu) * min_weight
    for i in np.argsort(-mu):
        add = min(max_weight - min_weight, spare)
        weights[i] += add
        spare -= add
    return weights


def _solve(objective, n: int, max_weight: float, min_weight: float, x0: np.ndarray | None = None,
           extra: dict | None = None) -> np.ndarray:
    """Shared SLSQP setup: weights sum to 1, each within [min_weight, max_weight], plus an optional constraint."""
    if x0 is None:
        x0 = np.full(n, 1.0 / n)
    bounds = [(min_weight, max_weight)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}] + ([extra] if extra else [])

    result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 500, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"Portfolio optimization failed to converge: {result.message}")

    weights = result.x
    # SLSQP can leave tiny (1e-9-scale) constraint violations from floating
    # point — clip to bounds and renormalize rather than returning weights
    # that don't quite sum to 1 or quite respect the bounds.
    weights = np.clip(weights, min_weight, max_weight)
    residual = 1.0 - weights.sum()
    for i in range(n):
        change = np.clip(residual, min_weight - weights[i], max_weight - weights[i])
        weights[i] += change
        residual -= change
    if not np.isfinite(weights).all() or abs(weights.sum() - 1) > 1e-8 or np.any(weights < min_weight-1e-9) or np.any(weights > max_weight+1e-9):
        raise RuntimeError("Portfolio solver returned invalid constraints")
    return weights


STRATEGIES = {
    "equal_weight": equal_weight,
    "min_variance": min_variance,
    "max_sharpe": max_sharpe,
    "risk_parity": risk_parity,
    "min_cvar": min_cvar,
}
