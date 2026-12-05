import numpy as np
import pandas as pd
import pytest

from forecasting import backtesting


def test_time_series_split_preserves_order_and_sizes():
    series = pd.Series(range(100), index=pd.date_range("2026-01-01", periods=100))
    train, test = backtesting.time_series_split(series, test_size=20)

    assert len(train) == 80
    assert len(test) == 20
    assert train.index.max() < test.index.min()  # train strictly precedes test in time


def test_time_series_split_rejects_test_size_too_large():
    series = pd.Series(range(10))
    with pytest.raises(ValueError):
        backtesting.time_series_split(series, test_size=10)


def test_time_series_split_rejects_non_positive_test_size():
    series = pd.Series(range(10))
    with pytest.raises(ValueError):
        backtesting.time_series_split(series, test_size=0)


def test_mae_known_value():
    actual = np.array([100.0, 110.0, 120.0])
    predicted = np.array([105.0, 105.0, 125.0])
    assert backtesting.mae(actual, predicted) == pytest.approx((5 + 5 + 5) / 3)


def test_rmse_known_value():
    actual = np.array([100.0, 110.0])
    predicted = np.array([104.0, 108.0])
    expected = np.sqrt(((4**2) + (2**2)) / 2)
    assert backtesting.rmse(actual, predicted) == pytest.approx(expected)


def test_mape_known_value():
    actual = np.array([100.0, 200.0])
    predicted = np.array([110.0, 180.0])
    expected = (0.10 + 0.10) / 2 * 100
    assert backtesting.mape(actual, predicted) == pytest.approx(expected)


def test_mape_returns_none_when_actual_contains_zero():
    actual = np.array([0.0, 100.0])
    predicted = np.array([1.0, 100.0])
    assert backtesting.mape(actual, predicted) is None


def test_rmse_penalizes_large_errors_more_than_mae():
    actual = np.array([100.0, 100.0, 100.0, 100.0])
    predicted = np.array([100.0, 100.0, 100.0, 120.0])  # one big miss, rest perfect
    assert backtesting.rmse(actual, predicted) > backtesting.mae(actual, predicted)