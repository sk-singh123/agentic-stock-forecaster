"""
Pure backtesting utilities: time-respecting train/test split and
error metrics. No DB, no forecasting library — testable in isolation.
"""

import numpy as np
import pandas as pd


def time_series_split(series: pd.Series, test_size: int) -> tuple[pd.Series, pd.Series]:
    if test_size <= 0:
        raise ValueError("test_size must be positive")
    if test_size >= len(series):
        raise ValueError(f"test_size ({test_size}) must be smaller than series length ({len(series)})")
    return series.iloc[:-test_size], series.iloc[-test_size:]


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if np.any(actual == 0):
        return None
    return float(np.mean(np.abs((actual - predicted) / actual)) * 100)


# --- scores for the model groups in forecasting/models/base.py ---

def mase(actual_return: float, predicted_return: float, scale: float) -> float:
    """Absolute cumulative-log-return error over the training window's mean absolute one-day log return."""
    return abs(actual_return - predicted_return) / scale


def crps_normal(actual: float, mean: float, sd: float) -> float:
    """Continuous ranked probability score of a normal forecast: like absolute error, but for a whole distribution."""
    from scipy.stats import norm
    z = (actual - mean) / sd
    return float(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)))


def crps_samples(actual: float, samples: np.ndarray) -> float:
    """CRPS of an empirical forecast distribution: E|X - y| - E|X - X'| / 2."""
    x = np.sort(np.asarray(samples, dtype=float))
    n = len(x)
    spread = 2 * np.sum((2 * np.arange(1, n + 1) - n - 1) * x) / n ** 2
    return float(np.mean(np.abs(x - actual)) - spread / 2)


def crps(result, h: int, actual_return: float) -> float:
    """CRPS of a ForecastResult's h-step cumulative log return."""
    if result.samples is not None:
        return crps_samples(actual_return, result.samples[:, h - 1])
    if result.sd is not None:
        return crps_normal(actual_return, result.point[h - 1], result.sd[h - 1])
    raise ValueError(f"{result.model} has no predictive distribution to score")


def qlike(realized_variance, forecast_variance):
    """QLIKE loss (lower is better). Ranks variance forecasts correctly even though realized variance is a
    noisy stand-in for true variance (Patton, 2011). This form stays finite when a realized value is zero."""
    f = np.asarray(forecast_variance, dtype=float)
    return np.log(f) + np.asarray(realized_variance, dtype=float) / f


def kupiec_test(breaches: int, observations: int, expected_rate: float) -> dict:
    """Kupiec's proportion-of-failures test: is the VaR breach rate consistent with the promised rate?

    A small p-value means the VaR is miscalibrated. It assumes independent days; clustered breaches
    (likely in a crisis) make it reject too easily.
    """
    from scipy.stats import chi2
    if observations < 1 or not 0 <= breaches <= observations:
        raise ValueError("need 0 <= breaches <= observations and at least one observation")

    def loglik(p):
        hit = breaches * np.log(p) if breaches else 0.0
        miss = (observations - breaches) * np.log(1 - p) if breaches < observations else 0.0
        return hit + miss

    rate = breaches / observations
    statistic = max(0.0, 2 * (loglik(rate) - loglik(expected_rate)))
    return {"rate": rate, "expected": expected_rate, "lr": float(statistic), "p_value": float(chi2.sf(statistic, 1))}
