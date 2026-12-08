"""Traffic light for the VaR model, and how much of the portfolio to keep invested."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from risk.ewma_evt_var import risk_config

COLOURS = ("green", "yellow", "red")
LOOKBACK = 250


def traffic_light(exceptions: pd.DataFrame, today_var: float, alpha: float = 0.01) -> dict:
    """Green, yellow or red: the worse of two signals.

    Model signal. Count exceptions over the last 250 days and take the binomial probability of seeing that many
    or fewer if the VaR were right. Below 95% is green, 95% to 99.99% yellow, above that red. For a 1% VaR
    over 250 days that's Basel's 0-4 / 5-9 / 10+.

    Level signal. Where today's VaR sits in its own history: below the 90th percentile green, below the 99th
    yellow, otherwise red. A correct VaR can still be telling you that risk is unusually high.
    """
    recent = exceptions["breach"].tail(LOOKBACK)
    count = int(recent.sum())
    probability = float(stats.binom.cdf(count, len(recent), alpha))
    model = 0 if probability < 0.95 else 1 if probability < 0.9999 else 2
    percentile = float(np.mean(exceptions["var"].to_numpy() <= today_var))
    level = 0 if percentile < 0.90 else 1 if percentile < 0.99 else 2
    return {"colour": COLOURS[max(model, level)], "model_signal": COLOURS[model], "level_signal": COLOURS[level],
            "exceptions": count, "days": len(recent), "expected_exceptions": alpha * len(recent),
            "cumulative_probability": probability, "var_percentile": percentile, "alpha": alpha}


def recommended_exposure(p_breach: float, current: float = 1.0, threshold: float | None = None,
                         minimum: float | None = None, maximum: float | None = None) -> dict:
    """(1 - P(breach)) x current exposure, within limits. No change unless P(breach) is above the threshold."""
    cfg = risk_config()["exposure"]
    threshold = cfg["probability_threshold"] if threshold is None else threshold
    minimum = cfg["minimum"] if minimum is None else minimum
    maximum = cfg["maximum"] if maximum is None else maximum
    if not 0 <= p_breach <= 1:
        raise ValueError("p_breach must be a probability")
    if not 0 <= minimum <= maximum <= 1:
        raise ValueError("need 0 <= minimum <= maximum <= 1")
    reduce = p_breach > threshold
    exposure = float(np.clip((1 - p_breach) * current, minimum, maximum)) if reduce else current
    exposure = min(exposure, current)  # a risk signal can cut the position, never add to it
    return {"exposure": exposure, "cash": 1 - exposure, "reduce": reduce and exposure < current,
            "p_breach": p_breach, "threshold": threshold}


def apply_exposure(weights: dict[str, float], exposure: float) -> dict[str, float]:
    """The same portfolio with a cash holding. Every stock shrinks by the same factor, so their mix doesn't change."""
    scaled = {s: w * exposure for s, w in weights.items()}
    return {**scaled, "CASH": 1 - sum(scaled.values())}
