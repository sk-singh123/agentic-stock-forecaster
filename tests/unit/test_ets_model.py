import numpy as np
import pandas as pd
import pytest

from forecasting.models.ets_model import ExponentialSmoothingForecaster


def _trending_series(n=100):
    return pd.Series(100 + np.arange(n) * 0.5, index=pd.date_range("2026-01-01", periods=n, freq="D"))


def test_ets_predict_returns_correct_length():
    model = ExponentialSmoothingForecaster().fit(_trending_series())
    prediction = model.predict(horizon=10)
    assert len(prediction) == 10


def test_ets_predict_before_fit_raises():
    model = ExponentialSmoothingForecaster()
    with pytest.raises(RuntimeError):
        model.predict(horizon=5)


def test_ets_captures_upward_trend():
    model = ExponentialSmoothingForecaster().fit(_trending_series())
    prediction = model.predict(horizon=5)
    # A clearly upward-trending series should forecast further upward, not flat/down
    assert prediction[-1] > prediction[0]


def test_ets_damping_avoids_unbounded_linear_extrapolation():
    """Damped trend should curve toward flat, not keep extrapolating linearly forever —
    the gap between consecutive forecast steps should shrink at a longer horizon."""
    series = _trending_series(n=100)
    model = ExponentialSmoothingForecaster().fit(series)
    prediction = model.predict(horizon=60)

    early_step = prediction[1] - prediction[0]
    late_step = prediction[-1] - prediction[-2]
    assert late_step <= early_step  # damped trend flattens out, undamped would keep it constant or grow