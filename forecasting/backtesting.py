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