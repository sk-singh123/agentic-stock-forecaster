import numpy as np
import pandas as pd
import pytest

from forecasting.models.arima_model import ARIMAForecaster


def _synthetic_series(seed: int, n: int) -> pd.Series:
    returns = np.random.RandomState(seed).normal(0.0005, 0.01, n)
    prices = 100 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=pd.date_range("2026-01-01", periods=n, freq="D"))


# --- explicit order path (backward-compatible, deterministic single fit) ---


def test_arima_predict_returns_correct_shapes():
    train = _synthetic_series(seed=0, n=200)
    model = ARIMAForecaster(order=(1, 1, 1)).fit(train)
    mean, lower, upper = model.predict(horizon=10)
    assert len(mean) == 10
    assert len(lower) == 10
    assert len(upper) == 10


def test_arima_confidence_interval_brackets_point_forecast():
    train = _synthetic_series(seed=1, n=200)
    model = ARIMAForecaster(order=(1, 1, 1)).fit(train)
    mean, lower, upper = model.predict(horizon=10)
    assert np.all(lower <= mean)
    assert np.all(mean <= upper)


def test_arima_predict_before_fit_raises():
    model = ARIMAForecaster()
    with pytest.raises(RuntimeError):
        model.predict(horizon=5)


def test_arima_explicit_order_skips_the_search():
    model = ARIMAForecaster(order=(1, 1, 1)).fit(_synthetic_series(seed=2, n=200))
    assert model.best_order == (1, 1, 1)
    assert model.differencing_order == 1


# --- differencing order selection (ADF test) ---


def test_select_differencing_order_finds_d1_for_a_random_walk():
    """A random walk (like stock prices) is non-stationary at d=0 but
    stationary after one difference — the classic case ARIMA's 'I' term exists for."""
    prices = _synthetic_series(seed=3, n=150).to_numpy()
    d = ARIMAForecaster.select_differencing_order(prices)
    assert d == 1


def test_select_differencing_order_finds_d0_for_already_stationary_noise():
    noise = np.random.RandomState(4).normal(100, 1, 150)  # no trend, no unit root
    d = ARIMAForecaster.select_differencing_order(noise)
    assert d == 0


def test_select_differencing_order_handles_tiny_series_without_crashing():
    tiny = np.array([100.0, 101.0, 99.0])
    d = ARIMAForecaster.select_differencing_order(tiny)  # must not raise
    assert 0 <= d <= 2


# --- auto order-selection path (uses ADF-selected d + AIC-selected p,q) ---


def test_arima_auto_mode_records_the_differencing_order_it_used():
    model = ARIMAForecaster().fit(_synthetic_series(seed=5, n=200))
    assert model.differencing_order in (0, 1, 2)
    assert model.best_order[1] == model.differencing_order  # order's middle term matches


def test_arima_auto_mode_produces_valid_forecast():
    model = ARIMAForecaster().fit(_synthetic_series(seed=6, n=200))
    mean, lower, upper = model.predict(horizon=10)
    assert len(mean) == 10
    assert np.all(lower <= mean) and np.all(mean <= upper)


def test_arima_auto_mode_falls_back_gracefully_on_near_constant_series():
    """Every candidate order might fail to converge on a degenerate series —
    must fall back rather than raising and killing the whole suite."""
    flat = pd.Series([100.0] * 50, index=pd.date_range("2026-01-01", periods=50, freq="D"))
    model = ARIMAForecaster().fit(flat)  # must not raise
    mean, _, _ = model.predict(horizon=5)
    assert len(mean) == 5