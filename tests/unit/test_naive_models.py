import numpy as np
import pandas as pd
import pytest

from forecasting.models.naive import DriftForecaster, NaiveForecaster


def test_naive_forecaster_repeats_last_value():
    train = pd.Series([100.0, 102.0, 101.0, 105.0])
    model = NaiveForecaster().fit(train)
    prediction = model.predict(horizon=5)

    assert len(prediction) == 5
    assert np.all(prediction == 105.0)


def test_drift_forecaster_extrapolates_linear_trend():
    # Perfectly linear: +2 per step
    train = pd.Series([100.0, 102.0, 104.0, 106.0, 108.0])
    model = DriftForecaster().fit(train)
    prediction = model.predict(horizon=3)

    assert prediction[0] == pytest.approx(110.0)
    assert prediction[1] == pytest.approx(112.0)
    assert prediction[2] == pytest.approx(114.0)


def test_drift_forecaster_handles_flat_series():
    train = pd.Series([50.0, 50.0, 50.0])
    model = DriftForecaster().fit(train)
    prediction = model.predict(horizon=4)
    assert np.all(prediction == pytest.approx(50.0))


def test_drift_forecaster_handles_single_point_without_crashing():
    train = pd.Series([50.0])
    model = DriftForecaster().fit(train)
    prediction = model.predict(horizon=3)
    assert np.all(prediction == pytest.approx(50.0))  # no drift computable, falls back flat