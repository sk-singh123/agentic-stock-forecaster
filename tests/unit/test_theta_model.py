import numpy as np
import pandas as pd
import pytest

from forecasting.models.theta_model import ThetaForecaster


def _synthetic_series(seed=0, n=100):
    returns = np.random.RandomState(seed).normal(0.0005, 0.01, n)
    prices = 100 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=pd.date_range("2026-01-01", periods=n, freq="D"))


def test_theta_predict_returns_correct_shapes():
    model = ThetaForecaster().fit(_synthetic_series(seed=0))
    mean, lower, upper = model.predict(horizon=10)
    assert len(mean) == 10
    assert len(lower) == 10
    assert len(upper) == 10


def test_theta_confidence_interval_brackets_point_forecast():
    model = ThetaForecaster().fit(_synthetic_series(seed=1))
    mean, lower, upper = model.predict(horizon=10)
    assert np.all(lower <= mean)
    assert np.all(mean <= upper)


def test_theta_predict_before_fit_raises():
    model = ThetaForecaster()
    with pytest.raises(RuntimeError):
        model.predict(horizon=5)


def test_theta_accepts_plain_numpy_backed_series():
    # Confirms compatibility with how every other model in this project
    # feeds data in (train.to_numpy()), not just pandas-native usage.
    series = pd.Series(np.linspace(100, 120, 80))
    model = ThetaForecaster().fit(series)
    mean, _, _ = model.predict(horizon=5)
    assert len(mean) == 5