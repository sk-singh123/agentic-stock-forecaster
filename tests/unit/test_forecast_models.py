"""The common model interface, checked the same way for every model in the registry."""

import numpy as np
import pandas as pd
import pytest

from forecasting import registry
from forecasting.models.base import ForecastResult, ModelUnavailable, as_history, log_returns

LIGHT = [m for m in registry.all_models() if not registry.is_heavy(m)]


def prices(n=700, seed=0, mu=0.0003, sigma=0.012):
    r = np.random.default_rng(seed).normal(mu, sigma, n)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2020-01-01", periods=n), name="adj_close")


@pytest.fixture(scope="module")
def series():
    return prices()


@pytest.mark.parametrize("name", LIGHT)
def test_every_model_honours_the_interface(name, series):
    result = registry.create(name).fit(series).predict(10)
    assert isinstance(result, ForecastResult)
    assert result.model == name and result.target == registry.target_of(name)
    assert result.point.shape == (10,) and np.isfinite(result.point).all()
    assert result.last_price == pytest.approx(series.iloc[-1])
    for level in result.lower:
        assert (result.lower[level] <= result.upper[level]).all()
    if result.lower:
        assert (result.lower[95] <= result.lower[80]).all() and (result.upper[95] >= result.upper[80]).all()


@pytest.mark.parametrize("name", LIGHT)
def test_every_model_is_reproducible(name, series):
    a, b = (registry.create(name).fit(series).predict(10) for _ in range(2))
    assert np.array_equal(a.point, b.point)
    assert all(np.array_equal(a.lower[k], b.lower[k]) for k in a.lower)


@pytest.mark.parametrize("name", registry.all_models())
def test_predict_before_fit_raises(name):
    with pytest.raises(RuntimeError, match="fit"):
        registry.model_class(name)().predict(5)


@pytest.mark.parametrize("name", LIGHT)
def test_forecasts_do_not_depend_on_price_level(name, series):
    """Models work on returns, so a stock split or a different currency can't change a forecast."""
    a = registry.create(name).fit(series).predict(5)
    b = registry.create(name).fit(series * 50).predict(5)
    assert np.allclose(a.point, b.point, rtol=1e-3, atol=1e-7)


def test_too_little_history_is_refused(series):
    with pytest.raises(ValueError, match="at least"):
        registry.create("garch").fit(series.iloc[:100])


def test_bad_prices_are_refused(series):
    bad = series.copy()
    bad.iloc[5] = -1
    with pytest.raises(ValueError, match="positive"):
        registry.create("naive").fit(bad)


def test_frame_and_series_inputs_agree(series):
    frame = pd.DataFrame({"adj_close": series, "volume": 1})
    assert np.array_equal(log_returns(series), log_returns(frame))
    with pytest.raises(ValueError, match="adj_close"):
        as_history(frame[["volume"]])


def test_result_refuses_the_wrong_kind_of_question(series):
    vol = registry.create("garch").fit(series).predict(5)
    with pytest.raises(ValueError, match="no price path"):
        vol.prices()
    ret = registry.create("naive").fit(series).predict(5)
    with pytest.raises(ValueError, match="not volatility"):
        ret.cumulative_variance()
    with pytest.raises(ValueError, match="target"):
        ForecastResult("x", "price", np.zeros(3))
    with pytest.raises(ValueError, match="non-finite"):
        ForecastResult("x", "return", np.array([0.0, np.nan]))


# --- registry ---

def test_old_models_are_gone():
    assert not {"drift", "ets", "theta", "lag_ridge", "ensemble", "nhits"} & set(registry.all_models())


def test_naive_is_always_enabled(monkeypatch):
    monkeypatch.setattr(registry, "config", lambda: {"return": {"enabled": ["arima"]}, "heavy": {"models": []}})
    assert registry.enabled("return") == ["naive", "arima"]


def test_every_enabled_model_is_in_the_group_it_is_listed_under():
    for group in registry.TARGET_GROUPS:
        assert all(registry.target_of(m) == group for m in registry.enabled(group))


def test_light_mode_skips_heavy_models_with_a_reason(monkeypatch):
    from config.settings import settings
    monkeypatch.setattr(settings, "heavy_models", "auto")
    monkeypatch.setattr(settings, "demo_mode", True)
    assert "light mode" in registry.unavailable_reason("cnn_lstm")
    assert registry.unavailable_reason("arima") is None
    with pytest.raises(ModelUnavailable, match="light mode"):
        registry.create("gnn_lstm")


def test_missing_torch_is_reported_not_crashed(monkeypatch):
    from config.settings import settings
    monkeypatch.setattr(settings, "heavy_models", "on")
    monkeypatch.setattr(registry.importlib.util, "find_spec", lambda name: None)
    assert "PyTorch" in registry.unavailable_reason("cnn_lstm")


def test_unknown_model_name():
    with pytest.raises(ValueError, match="unknown model"):
        registry.model_class("theta")


# --- naive ---

def test_naive_forecasts_no_change_and_widens_with_sqrt_h(series):
    result = registry.create("naive").fit(series).predict(16)
    assert np.allclose(result.prices(), series.iloc[-1])
    width = result.upper[95] - result.lower[95]
    assert width[15] / width[0] == pytest.approx(4.0)


# --- ARIMA ---

def test_arima_finds_autocorrelation_that_is_there():
    rng = np.random.default_rng(3)
    r = np.zeros(1500)
    for t in range(1, 1500):
        r[t] = 0.5 * r[t - 1] + rng.normal(0, 0.01)
    s = pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2018-01-01", periods=1500))
    from forecasting.models.arima_model import ARIMAForecaster
    model = ARIMAForecaster(order=(1, 0)).fit(s)
    assert model._fitted.arparams[0] == pytest.approx(0.5, abs=0.06)
    # AR(1) with phi=0.5: the 2-step cumulative variance is sigma^2 (1 + 1.5^2).
    sd = model.predict(2).sd
    phi = model._fitted.arparams[0]
    assert sd[1] / sd[0] == pytest.approx(np.sqrt(1 + (1 + phi) ** 2))
    assert ARIMAForecaster().fit(s).best_order != (0, 0)


def test_arima_on_white_noise_is_close_to_naive(series):
    arima = registry.create("arima").fit(series).predict(5)
    naive = registry.create("naive").fit(series).predict(5)
    assert abs(arima.point[4]) < 0.3 * naive.sd[4]


def test_arima_survives_a_flat_series():
    flat = pd.Series(100.0, index=pd.bdate_range("2022-01-01", periods=200))
    assert np.allclose(registry.create("arima").fit(flat).predict(5).prices(), 100.0)


# --- GARCH family ---

def garch_prices(n=3000, omega=2e-6, alpha=0.08, beta=0.9, seed=1):
    rng = np.random.default_rng(seed)
    r, var = np.zeros(n), omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = rng.normal(0, np.sqrt(var))
        var = omega + alpha * r[t] ** 2 + beta * var
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2012-01-01", periods=n)), var


def test_garch_recovers_the_parameters_that_made_the_data():
    series, next_var = garch_prices()
    result = registry.create("garch").fit(series).predict(10)
    fitted = result.params["coefficients"]
    assert fitted["alpha[1]"] == pytest.approx(0.08, abs=0.03)
    assert fitted["beta[1]"] == pytest.approx(0.90, abs=0.04)
    assert result.point[0] == pytest.approx(next_var, rel=0.25)


def test_garch_mean_reverts_after_a_shock():
    series, _ = garch_prices()
    shocked = pd.concat([series, pd.Series([series.iloc[-1] * 0.9], index=[series.index[-1] + pd.Timedelta(days=3)])])
    calm = registry.create("garch").fit(series).predict(60).point
    after = registry.create("garch").fit(shocked).predict(60).point
    assert after[0] > 2 * calm[0] and after[-1] < after[0]


def test_every_garch_variant_orders_calm_and_wild_markets(series):
    wild = prices(seed=0, sigma=0.03)
    for name in ("arch", "garch", "egarch", "gjr_garch", "rolling_std", "ewma"):
        low = registry.create(name).fit(series).predict(5).annualized_volatility()
        high = registry.create(name).fit(wild).predict(5).annualized_volatility()
        assert high > 1.8 * low, name


def test_egarch_survives_exploding_paths(series, monkeypatch):
    model = registry.create("egarch").fit(series)
    real = model._simulate

    def explode(horizon, n_paths):
        out = real(horizon, n_paths)
        out.simulations.residual_variances[-1, :5, -1] = np.inf
        return out
    expected = model.predict(10).point
    monkeypatch.setattr(model, "_simulate", explode)
    point = model.predict(10).point
    assert np.isfinite(point).all() and np.array_equal(point[:-1], expected[:-1]) and point[-1] > expected[-1]


def test_volatility_units():
    result = ForecastResult("x", "volatility", np.full(21, 0.01 ** 2))
    assert result.annualized_volatility() == pytest.approx(0.01 * np.sqrt(252))
    assert result.cumulative_variance()[20] == pytest.approx(21e-4)


# --- Monte Carlo ---

def test_gbm_matches_its_closed_form(series):
    model = registry.create("mc_gbm").fit(series)
    samples = model.predict(20).samples
    assert samples.shape == (10_000, 20)
    assert samples[:, -1].mean() == pytest.approx(20 * model.mu, abs=1e-9)  # antithetic pairs are exact
    assert samples[:, -1].std() == pytest.approx(model.sigma * np.sqrt(20), rel=0.02)


def test_bootstrap_only_reuses_real_returns(series):
    model = registry.create("mc_bootstrap").fit(series)
    first_day = model.predict(5).samples[:, 0]
    assert np.isin(first_day, model.returns).all()
    assert first_day.std() == pytest.approx(model.sigma, rel=0.05)


def test_risk_measures_are_ordered_and_sign_correct():
    from forecasting.models.monte_carlo_model import risk_measures
    risk = risk_measures(np.random.default_rng(0).normal(0, 0.05, 50_000))
    assert 0 < risk["var_95"] < risk["cvar_95"] < risk["cvar_99"] and risk["var_95"] < risk["var_99"]
    assert risk["var_95"] == pytest.approx(1 - np.exp(-1.645 * 0.05), rel=0.02)
    assert risk["prob_loss"] == pytest.approx(0.5, abs=0.01)


def test_n_paths_is_respected(series):
    assert len(registry.create("mc_bootstrap").fit(series).predict(3, n_paths=501).samples) == 501


# --- scores ---

def test_crps_normal_and_samples_agree():
    from forecasting.backtesting import crps_normal, crps_samples
    draws = np.random.default_rng(0).normal(0.01, 0.05, 20_000)
    assert crps_samples(0.03, draws) == pytest.approx(crps_normal(0.03, 0.01, 0.05), rel=0.02)


def test_crps_of_a_point_mass_is_absolute_error():
    from forecasting.backtesting import crps_samples
    assert crps_samples(0.03, np.array([0.01])) == pytest.approx(0.02)


def test_qlike_is_lowest_at_the_true_variance():
    from forecasting.backtesting import qlike
    realized = np.random.default_rng(0).normal(0, 0.02, 100_000) ** 2
    losses = {f: qlike(realized, f ** 2).mean() for f in (0.01, 0.015, 0.02, 0.025, 0.03)}
    assert min(losses, key=losses.get) == 0.02


def test_kupiec_accepts_the_right_rate_and_rejects_the_wrong_one():
    from forecasting.backtesting import kupiec_test
    assert kupiec_test(50, 1000, 0.05)["p_value"] == pytest.approx(1.0)
    assert kupiec_test(90, 1000, 0.05)["p_value"] < 0.001
    assert kupiec_test(0, 250, 0.01)["lr"] == pytest.approx(-2 * 250 * np.log(0.99))
    with pytest.raises(ValueError):
        kupiec_test(5, 0, 0.05)


def test_tuned_settings_are_valid_for_the_networks():
    from dataclasses import fields

    from forecasting import registry
    from forecasting.models.neural_common import NetConfig
    for name in ("cnn_lstm", "gnn_lstm"):
        assert registry.tuned(name) and set(registry.tuned(name)) <= {f.name for f in fields(NetConfig)}
    assert registry.tuned("naive") == {}


def test_tuning_never_sees_the_locked_test_period():
    from research.forecast_study import DEV_ORIGINS, MAX_H, TEST_ORIGINS, market_frames, origin_positions
    from research.tune import before_test
    frames = market_frames("US", 3)
    dates = next(iter(frames.values())).index
    first_test = dates[origin_positions(len(dates), DEV_ORIGINS + TEST_ORIGINS)[DEV_ORIGINS]]
    cut, positions = before_test(frames)
    assert all(f.index[-1] < first_test for f in cut.values())
    assert max(positions) + MAX_H < len(next(iter(cut.values())))
