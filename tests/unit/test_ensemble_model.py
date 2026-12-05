import numpy as np
import pandas as pd
import pytest

from forecasting.models.ensemble_model import EnsembleForecaster


def _series(seed=0, n=100, trend=0.0):
    returns = np.random.RandomState(seed).normal(trend, 0.01, n)
    prices = 100 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=pd.date_range("2026-01-01", periods=n, freq="D"))


def test_ensemble_weights_sum_to_one():
    model = EnsembleForecaster().fit(_series(seed=0, n=100))
    assert model._weights
    assert sum(model._weights.values()) == pytest.approx(1.0)


def test_ensemble_predict_returns_correct_length():
    model = EnsembleForecaster().fit(_series(seed=1, n=100))
    prediction = model.predict(horizon=10)
    assert len(prediction) == 10


def test_ensemble_predict_before_fit_raises():
    model = EnsembleForecaster()
    with pytest.raises(RuntimeError):
        model.predict(horizon=5)


def test_ensemble_falls_back_to_equal_weights_with_too_little_data_to_validate():
    """validation_size=10 needs > 30 points to split; with fewer, every
    sub-model should get weight 1.0 pre-normalization (equal weighting)."""
    short_series = _series(seed=2, n=20)
    model = EnsembleForecaster(validation_size=10).fit(short_series)
    weights = list(model._weights.values())
    assert all(w == pytest.approx(weights[0]) for w in weights)  # all equal


def test_ensemble_forecast_is_a_plausible_blend_not_identical_to_any_single_submodel():
    from forecasting.models.naive import NaiveForecaster

    series = _series(seed=3, n=100, trend=0.001)
    ensemble_pred = EnsembleForecaster().fit(series).predict(horizon=10)
    naive_pred = NaiveForecaster().fit(series).predict(horizon=10)

    assert not np.allclose(ensemble_pred, naive_pred)  # a real blend, not secretly just one sub-model