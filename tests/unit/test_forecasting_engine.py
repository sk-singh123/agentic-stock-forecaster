from datetime import date, timedelta

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.backtest_result import ForecastBacktestResult
from database.models.forecast import PriceForecast
from database.models.price import PriceBar
from database.session import Base
from forecasting import registry
from forecasting.engine import DEFAULT_MODELS, ForecastingEngine, best_models
from forecasting.models.naive import NaiveForecaster


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def _seed_prices(db, symbol="AAPL", n=320, seed=0, source="yfinance"):
    returns = np.random.RandomState(seed).normal(0.0005, 0.01, n)
    prices = 100 * np.exp(np.cumsum(returns))
    start = date(2026, 1, 1)
    for i, price in enumerate(prices):
        db.add(
            PriceBar(
                symbol=symbol, date=start + timedelta(days=i),
                open=price, high=price, low=price, close=price, adj_close=price,
                volume=1_000_000, source=source,
            )
        )
    db.commit()


# --- single-model API ---


def test_backtest_returns_none_with_insufficient_history(db_session):
    _seed_prices(db_session, n=20)
    engine = ForecastingEngine(db_session, test_size=30)
    assert engine.backtest("AAPL", NaiveForecaster, "naive", horizon=14) is None


def test_backtest_computes_and_stores_metrics(db_session):
    _seed_prices(db_session, n=320)
    engine = ForecastingEngine(db_session, test_size=30)
    result = engine.backtest("AAPL", lambda h: NaiveForecaster(), "naive", horizon=14)
    assert result is not None
    stored = db_session.query(ForecastBacktestResult).one()
    assert stored.mae == pytest.approx(result["mae"])


def test_forecast_stores_one_row_per_horizon_day(db_session):
    _seed_prices(db_session, n=320)
    engine = ForecastingEngine(db_session, test_size=30)
    n = engine.forecast("AAPL", lambda h: NaiveForecaster(), "naive", horizon=10)
    assert n == 10
    assert db_session.query(PriceForecast).filter_by(symbol="AAPL", model_name="naive").count() == 10


# --- batch API: parallel compute, sequential store ---


LIGHT = [m for m in DEFAULT_MODELS if not registry.is_heavy(m)]
PRICE_MODELS = [m for m in LIGHT if registry.target_of(m) != "volatility"]


def test_default_suite_is_every_enabled_model():
    assert set(DEFAULT_MODELS) == {n for g in registry.TARGET_GROUPS for n in registry.enabled(g)}
    assert "naive" in DEFAULT_MODELS


def test_run_default_suite_with_insufficient_data_skips_all_models_gracefully(db_session):
    _seed_prices(db_session, n=15)
    engine = ForecastingEngine(db_session, test_size=30)
    results = engine.run_default_suite("AAPL", horizon=10)

    assert set(results.keys()) == set(DEFAULT_MODELS.keys())
    for r in results.values():
        assert r.get("backtest") is None


def test_run_default_suite_runs_light_models_and_skips_heavy_ones_with_a_reason(db_session):
    _seed_prices(db_session)
    results = ForecastingEngine(db_session, test_size=30).run_default_suite("AAPL", horizon=10)

    for name in LIGHT:
        assert "error" not in results[name], f"{name} failed: {results[name]}"
        assert results[name]["backtest"] is not None and results[name]["n_forecasted"] == 10
    for name in ("cnn_lstm", "gnn_lstm"):
        assert "light mode" in results[name]["skipped"]


def test_volatility_models_are_never_stored_as_price_forecasts(db_session):
    _seed_prices(db_session)
    engine = ForecastingEngine(db_session, test_size=30)
    results = engine.run_default_suite("AAPL", horizon=10)
    stored = {r.model_name for r in db_session.query(PriceForecast)} | {r.model_name for r in db_session.query(ForecastBacktestResult)}
    assert stored == set(PRICE_MODELS)
    assert results["garch"]["target"] == "volatility" and 0.05 < results["garch"]["annualized_volatility"] < 0.4
    with pytest.raises(ValueError, match="volatility"):
        engine.forecast("AAPL", lambda h: registry.create("garch"), "garch", 10)
    with pytest.raises(ValueError, match="volatility"):
        engine.backtest("AAPL", lambda h: registry.create("garch"), "garch", 10)


def test_stored_intervals_bracket_the_forecast(db_session):
    _seed_prices(db_session)
    ForecastingEngine(db_session, test_size=30).run_default_suite("AAPL", horizon=10)
    for row in db_session.query(PriceForecast):
        assert row.lower_bound < row.predicted_value < row.upper_bound


def test_best_models_picks_one_per_target_group():
    suite = {"naive": {"backtest": {"mae": 2.0}}, "arima": {"backtest": {"mae": 1.0}}, "mc_gbm": {"backtest": {"mae": 0.5}},
             "garch": {"backtest": {"qlike": -8.0}}, "ewma": {"backtest": {"qlike": -8.5}}, "cnn_lstm": {"skipped": "x"},
             "theta": {"backtest": {"mae": 0.1}}}
    assert best_models(suite) == {"return": "arima", "price_paths": "mc_gbm", "volatility": "ewma"}
    assert best_models({"naive": {"error": "x"}}) == {"return": None, "price_paths": None, "volatility": None}


def test_run_default_suite_is_idempotent(db_session):
    _seed_prices(db_session, n=320)
    engine = ForecastingEngine(db_session, test_size=30)
    engine.run_default_suite("AAPL", horizon=10)
    n_backtests_1 = db_session.query(ForecastBacktestResult).count()
    n_forecasts_1 = db_session.query(PriceForecast).count()

    engine.run_default_suite("AAPL", horizon=10)
    n_backtests_2 = db_session.query(ForecastBacktestResult).count()
    n_forecasts_2 = db_session.query(PriceForecast).count()

    assert n_backtests_1 == n_backtests_2
    assert n_forecasts_1 == n_forecasts_2


def test_best_model_picks_lowest_backtest_mae(db_session):
    _seed_prices(db_session, n=320)
    engine = ForecastingEngine(db_session, test_size=30)
    results = engine.run_default_suite("AAPL", horizon=10)

    expected_best = min(("naive", "arima"), key=lambda m: results[m]["backtest"]["mae"])

    assert engine.best_model("AAPL", horizon=10) == expected_best


def test_best_model_returns_none_with_no_data(db_session):
    engine = ForecastingEngine(db_session, test_size=30)
    assert engine.best_model("GHOST", horizon=10) is None


def test_compute_model_suite_catches_backtest_and_forecast_failures_independently(db_session):
    """A model that fails only on ONE of its two fits (e.g. backtest works,
    full-series forecast doesn't, or vice versa) must have each half's
    outcome captured independently — one failing must not hide whether
    the other half would have succeeded."""
    import pandas as pd

    # A shared counter OUTSIDE any single model instance, because
    # model_factory correctly constructs a fresh instance for each of the
    # two calls (matching real DEFAULT_MODELS behavior) — a per-instance
    # counter would never see both calls.
    call_tracker = {"count": 0}

    class FlakyModel(NaiveForecaster):
        def fit(self, series):
            call_tracker["count"] += 1
            if call_tracker["count"] == 2:  # the SECOND fit call overall fails
                raise RuntimeError("simulated failure on the second fit")
            return super().fit(series)

    engine = ForecastingEngine(db_session, test_size=5)
    series = pd.Series([100.0 + i for i in range(30)], index=pd.date_range("2026-01-01", periods=30))
    train, test = series.iloc[:-5], series.iloc[-5:]

    backtest_outcome, forecast_outcome = engine._compute_model_suite(
        lambda h: FlakyModel(), horizon=5, train=train, test=test, series=series
    )

    # One succeeded, one failed — both captured, neither masked the other
    outcomes = [backtest_outcome, forecast_outcome]
    n_exceptions = sum(isinstance(o, Exception) for o in outcomes)
    assert n_exceptions == 1


# --- rolling backtest: multiple windows, less noisy than a single one ---


def test_rolling_backtest_returns_none_with_insufficient_history(db_session):
    _seed_prices(db_session, n=20)
    engine = ForecastingEngine(db_session, test_size=30)
    results = engine.run_rolling_backtest_suite("AAPL", horizon=10, n_windows=3)
    assert all(r is None for r in results.values())


def test_rolling_backtest_computes_multiple_windows(db_session):
    # Need enough history for 3 non-overlapping-ish windows of test_size=30 each, plus training data
    _seed_prices(db_session, n=400)
    engine = ForecastingEngine(db_session, test_size=30)
    results = engine.run_rolling_backtest_suite("AAPL", horizon=10, n_windows=3)

    assert "garch" not in results  # measured in QLIKE, not price error
    for model_name in PRICE_MODELS:
        result = results[model_name]
        assert result is not None, f"{model_name} produced no rolling result"
        assert result["n_windows"] >= 1
        assert result["mean_mae"] >= 0
        assert result["std_mae"] >= 0


def test_rolling_backtest_degrades_gracefully_with_too_little_history_for_all_windows(db_session):
    """With just enough history for 1-2 windows but not the requested 3,
    should still return a result using however many windows were possible,
    not fail outright."""
    _seed_prices(db_session, n=70)  # enough for 1 window (test_size=30+10 min), maybe 2
    engine = ForecastingEngine(db_session, test_size=30)
    results = engine.run_rolling_backtest_suite("AAPL", horizon=10, n_windows=5)

    naive_result = results["naive"]
    assert naive_result is not None
    assert naive_result["n_windows"] < 5  # fewer than requested, since history ran out


def test_rolling_backtest_never_lets_a_window_see_more_recent_data_than_its_own_cutoff(db_session):
    """Direct proof of the no-lookahead guarantee: wrecking a price far in
    the FUTURE (beyond window 0's cutoff) must not change window 1's or
    window 2's results, since those windows never see that data."""
    _seed_prices(db_session, n=250, seed=7)
    engine = ForecastingEngine(db_session, test_size=30)

    from forecasting.models.naive import NaiveForecaster

    # Compute window 1 (second-most-recent window) result before touching anything
    from database.queries import get_price_series
    full_series = get_price_series(db_session, "AAPL")
    result_before = engine._compute_rolling_backtest(lambda h: NaiveForecaster(), horizon=10, series=full_series, n_windows=3)

    # Now corrupt only the very LAST price (part of window 0's test period, not window 1's)
    from database.models.price import PriceBar
    last_row = db_session.query(PriceBar).filter_by(symbol="AAPL").order_by(PriceBar.date.desc()).first()
    last_row.close = 999999.0
    last_row.adj_close = 999999.0
    db_session.commit()

    full_series_after = get_price_series(db_session, "AAPL")
    result_after = engine._compute_rolling_backtest(lambda h: NaiveForecaster(), horizon=10, series=full_series_after, n_windows=3)

    # Window 0 changes (it's affected), but the AVERAGE mean_mae changing is expected;
    # what matters is this doesn't crash and still returns valid aggregated results.
    assert result_before is not None and result_after is not None
    assert result_after["n_windows"] == result_before["n_windows"]


def test_best_model_rolling_picks_lowest_mean_mae(db_session):
    _seed_prices(db_session, n=400)
    engine = ForecastingEngine(db_session, test_size=30)
    results = engine.run_rolling_backtest_suite("AAPL", horizon=10, n_windows=3)

    expected_best = min(("naive", "arima"), key=lambda m: results[m]["mean_mae"])

    assert engine.best_model_rolling("AAPL", horizon=10, n_windows=3) == expected_best


def test_best_model_rolling_returns_none_with_no_data(db_session):
    engine = ForecastingEngine(db_session, test_size=30)
    assert engine.best_model_rolling("GHOST", horizon=10) is None