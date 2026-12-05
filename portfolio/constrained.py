"""Exact integer-basis-point allocations, validated after optimization."""
import math
import numpy as np
import pandas as pd
from portfolio.optimizer import min_variance, _validate_weight_bounds


def bounds(n, cap):
    if not isinstance(n, int) or not 1 <= n <= 100:
        raise ValueError("N must be an integer between 1 and 100")
    if not np.isfinite(cap) or not 0 < cap <= 1:
        raise ValueError("Maximum weight must be between 0% and 100%")
    minimum = math.ceil(10000 * min(0.01, 0.5 / n))
    maximum = math.floor(cap * 10000 + 1e-8)
    _validate_weight_bounds(n, maximum / 10000, minimum / 10000)
    return minimum, maximum


def round_weights(weights, cap):
    lo, hi = bounds(len(weights), cap)
    values = np.asarray(weights, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite optimizer output")
    target = values * 10000
    units = np.clip(np.floor(target).astype(int), lo, hi)
    while units.sum() != 10000:
        direction = 1 if units.sum() < 10000 else -1
        eligible = np.flatnonzero(units < hi if direction == 1 else units > lo)
        if not len(eligible):
            raise ValueError("Unable to round within constraints")
        residual = (target - units) * direction
        idx = eligible[np.argmax(residual[eligible])]
        units[idx] += direction
    assert units.sum() == 10000 and (units >= lo).all() and (units <= hi).all()
    return pd.Series(units / 10000, index=weights.index)


def allocate(returns, cap, preference):
    n = len(returns.columns)
    lo, _ = bounds(n, cap)
    warning = None
    try:
        defensive = min_variance(returns.cov() * 252, cap, lo / 10000)
        # Convex blending preserves bounds; no noisy return forecasts used as expectations.
        blend = {"Conservative": 1.0, "Balanced": 0.5, "Growth": 0.0}[preference]
        weights = blend * defensive + (1 - blend) / n
    except (RuntimeError, ValueError) as exc:
        warning = f"Minimum-variance solver failed ({type(exc).__name__}); constraint-valid equal-weight fallback."
        weights = pd.Series(1 / n, index=returns.columns)
    return round_weights(weights, cap), warning
