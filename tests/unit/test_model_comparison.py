import numpy as np
import pandas as pd
import pytest

from forecasting.model_comparison import compare_forecast_models, diebold_mariano_test, rolling_origin_h_step_errors
from forecasting.models.base import BaseForecaster, ForecastResult


# --- core correctness -----------------------------------------------

def test_identical_predictions_are_not_significant():
    actual = np.array([100.0, 101.0, 99.0, 102.0, 98.0])
    pred = np.array([100.5, 100.5, 100.5, 100.5, 100.5])
    result = diebold_mariano_test(actual, pred, pred, h=1)
    assert result["dm_statistic"] == 0.0
    assert result["p_value"] == 1.0
    assert not result["significant"]
    assert result["note"] is not None


def test_clearly_better_model_is_detected_as_significant():
    rng = np.random.RandomState(0)
    n = 200
    actual = 100 + rng.normal(0, 1, n)
    predicted_good = actual + rng.normal(0, 0.5, n)
    predicted_bad = actual + rng.normal(0, 5.0, n)

    result = diebold_mariano_test(actual, predicted_good, predicted_bad, h=1)
    assert result["significant"]
    assert result["mean_loss_diff"] < 0
    assert result["p_value"] < 0.05


def test_similar_models_are_not_significantly_different():
    rng = np.random.RandomState(1)
    n = 60
    actual = 100 + rng.normal(0, 1, n)
    predicted_a = actual + rng.normal(0, 1.0, n)
    predicted_b = actual + rng.normal(0, 1.02, n)

    result = diebold_mariano_test(actual, predicted_a, predicted_b, h=1)
    assert not result["significant"]


def test_absolute_loss_option_runs_and_differs_from_squared():
    rng = np.random.RandomState(2)
    n = 100
    actual = 100 + rng.normal(0, 1, n)
    pred_a = actual + rng.normal(0, 0.5, n)
    pred_b = actual + rng.normal(0, 2.0, n)

    squared_result = diebold_mariano_test(actual, pred_a, pred_b, h=1, loss="squared")
    absolute_result = diebold_mariano_test(actual, pred_a, pred_b, h=1, loss="absolute")
    assert squared_result["dm_statistic"] != absolute_result["dm_statistic"]
    assert absolute_result["significant"]


# --- hand-checkable statistic -------------------------------------------

def test_dm_statistic_matches_manual_calculation_h1():
    actual = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    pred_a = np.array([11.0, 19.0, 32.0, 38.0, 52.0, 58.0])
    pred_b = np.array([15.0, 25.0, 35.0, 45.0, 55.0, 65.0])

    loss_a = (actual - pred_a) ** 2
    loss_b = (actual - pred_b) ** 2
    d = loss_a - loss_b
    expected_d_bar = d.mean()

    result = diebold_mariano_test(actual, pred_a, pred_b, h=1)
    assert result["mean_loss_diff"] == pytest.approx(expected_d_bar)
    n = len(actual)
    gamma_0 = np.var(d, ddof=0)
    var_d_bar = gamma_0 / n
    expected_dm_raw = expected_d_bar / np.sqrt(var_d_bar)
    correction = np.sqrt((n + 1 - 2 * 1 + 1 * 0 / n) / n)
    expected_dm_corrected = expected_dm_raw * correction
    assert result["dm_statistic"] == pytest.approx(expected_dm_corrected, rel=1e-6)


# --- validation -------------------------------------------------------

def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="same length"):
        diebold_mariano_test(np.array([1, 2, 3]), np.array([1, 2]), np.array([1, 2, 3]))


def test_invalid_loss_raises():
    with pytest.raises(ValueError, match="loss must be"):
        diebold_mariano_test(np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([1.0, 2.0]), loss="huber")


def test_invalid_horizon_raises():
    with pytest.raises(ValueError, match="h \\(forecast horizon\\)"):
        diebold_mariano_test(np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([1.0, 2.0]), h=0)


# --- compare_forecast_models orchestration -------------------------------

class _ConstantForecaster(BaseForecaster):
    """Tiny fake model: always predicts a fixed offset from the last training price."""
    name, target, min_history = "constant", "return", 1

    def __init__(self, offset):
        super().__init__()
        self.offset = offset

    def _fit(self, history):
        pass

    def _predict(self, horizon, n_paths=None):
        return ForecastResult(self.name, self.target, np.full(horizon, np.log((self.last_price + self.offset) / self.last_price)))


def test_compare_forecast_models_orchestration():
    dates = pd.bdate_range("2024-01-01", periods=100)
    series = pd.Series(100 + np.cumsum(np.random.RandomState(3).normal(0, 0.1, 100)), index=dates)

    result = compare_forecast_models(
        series,
        model_factory_a=lambda h: _ConstantForecaster(offset=0.01),
        model_factory_b=lambda h: _ConstantForecaster(offset=5.0),
        model_name_a="tiny_offset", model_name_b="big_offset",
        horizon=5, initial_train_size=50, step=1,
    )
    assert result["n_origins"] > 30
    assert result["lower_loss_model"] == "tiny_offset"
    assert result["significantly_better_model"] == "tiny_offset"
    assert result["model_a"] == "tiny_offset"
    assert result["model_b"] == "big_offset"


def test_compare_forecast_models_reports_observed_without_overclaiming_significance():
    dates = pd.bdate_range("2024-01-01", periods=100)
    series = pd.Series(100 + np.cumsum(np.random.RandomState(4).normal(0, 0.1, 100)), index=dates)

    result = compare_forecast_models(
        series,
        model_factory_a=lambda h: _ConstantForecaster(offset=0.05),
        model_factory_b=lambda h: _ConstantForecaster(offset=0.06),
        model_name_a="a", model_name_b="b",
        horizon=5, initial_train_size=50, step=1,
    )
    assert result["lower_loss_model"] in ("a", "b")
    assert result["significantly_better_model"] is None


# --- rolling_origin_h_step_errors: the actual fix, tested directly --------

def test_rolling_origin_produces_one_point_per_origin():
    dates = pd.bdate_range("2024-01-01", periods=100)
    series = pd.Series(np.arange(100, 200), index=dates)

    actual, predicted = rolling_origin_h_step_errors(
        series, model_factory=lambda h: _ConstantForecaster(offset=0), horizon=5, initial_train_size=50, step=1
    )
    expected_n_origins = len(range(50, 100 - 5 + 1, 1))
    assert len(actual) == expected_n_origins == len(predicted)


def test_rolling_origin_step_reduces_number_of_origins():
    dates = pd.bdate_range("2024-01-01", periods=100)
    series = pd.Series(np.arange(100, 200), index=dates)

    actual_step1, _ = rolling_origin_h_step_errors(series, lambda h: _ConstantForecaster(0), horizon=5, initial_train_size=50, step=1)
    actual_step5, _ = rolling_origin_h_step_errors(series, lambda h: _ConstantForecaster(0), horizon=5, initial_train_size=50, step=5)
    assert len(actual_step5) < len(actual_step1)


def test_rolling_origin_raises_when_no_valid_origin_exists():
    dates = pd.bdate_range("2024-01-01", periods=20)
    series = pd.Series(np.arange(100, 120), index=dates)
    with pytest.raises(ValueError, match="exceeds the series"):
        rolling_origin_h_step_errors(series, lambda h: _ConstantForecaster(0), horizon=10, initial_train_size=15)