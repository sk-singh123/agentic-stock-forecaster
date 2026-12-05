from datetime import date, timedelta

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from dashboard.data_access import (
    get_best_model_name,
    get_correlation_matrix_df,
    get_forecast_bounds_with_anchor,
    get_forecast_series,
    get_forecast_series_with_anchor,
    get_latest_screening_table,
    get_price_history,
    get_risk_table,
    get_symbol_snapshot,
)
from database.models.backtest_result import ForecastBacktestResult
from database.models.correlation import StockCorrelation
from database.models.financial_metric import FinancialMetric
from database.models.forecast import PriceForecast
from database.models.price import PriceBar
from database.models.risk_metric import RiskMetric
from database.models.screening_result import StockScreeningResult
from database.session import Base


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


# --- screening table ---


def test_get_latest_screening_table_uses_most_recent_run_only(db_session):
    db_session.add(StockScreeningResult(run_id="old", symbol="AAPL", screened_at=date(2026, 1, 1), passed=False, score=None, data_completeness=0.5, reasons="old"))
    db_session.add(StockScreeningResult(run_id="new", symbol="AAPL", screened_at=date(2026, 7, 1), passed=True, score=0.8, data_completeness=1.0, reasons=""))
    db_session.add(StockScreeningResult(run_id="new", symbol="MSFT", screened_at=date(2026, 7, 1), passed=False, score=0.3, data_completeness=1.0, reasons="weak roe"))
    db_session.commit()

    table = get_latest_screening_table(db_session)
    assert set(table["symbol"]) == {"AAPL", "MSFT"}
    assert "old" not in table["reasons"].values


def test_get_latest_screening_table_sorted_by_score_descending(db_session):
    db_session.add(StockScreeningResult(run_id="r1", symbol="LOW", screened_at=date(2026, 7, 1), passed=True, score=0.2, data_completeness=1.0, reasons=""))
    db_session.add(StockScreeningResult(run_id="r1", symbol="HIGH", screened_at=date(2026, 7, 1), passed=True, score=0.9, data_completeness=1.0, reasons=""))
    db_session.commit()

    table = get_latest_screening_table(db_session)
    assert list(table["symbol"]) == ["HIGH", "LOW"]


def test_get_latest_screening_table_empty_when_no_runs(db_session):
    table = get_latest_screening_table(db_session)
    assert table.empty
    assert "symbol" in table.columns


# --- symbol snapshot ---


def test_get_symbol_snapshot_combines_all_categories(db_session):
    db_session.add(FinancialMetric(symbol="AAPL", period_end=date(2025, 12, 31), period_type="annual", metric_name="net_margin", value=0.25))
    db_session.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 7, 1), window_days=252, metric_name="volatility", value=0.3))
    db_session.commit()

    snapshot = get_symbol_snapshot(db_session, "AAPL")
    assert snapshot["metrics"] == {"net_margin": 0.25}
    assert snapshot["risk"] == {"volatility": 0.3}
    assert snapshot["screening"] is None
    assert snapshot["forecasts"] == {}


# --- price history ---


def _seed_prices(db, symbol, n=10, start=date(2026, 1, 1)):
    for i in range(n):
        db.add(PriceBar(symbol=symbol, date=start + timedelta(days=i), open=100 + i, high=100 + i, low=100 + i, close=100 + i, adj_close=100 + i, volume=1, source="yfinance"))
    db.commit()


def test_get_price_history_returns_close_column(db_session):
    _seed_prices(db_session, "AAPL", n=10)
    df = get_price_history(db_session, "AAPL")
    assert list(df.columns) == ["close"]
    assert len(df) == 10


def test_get_price_history_respects_lookback(db_session):
    _seed_prices(db_session, "AAPL", n=10)
    df = get_price_history(db_session, "AAPL", lookback_days=3)
    assert len(df) == 3
    assert df["close"].iloc[-1] == 109  # the most recent day


def test_get_price_history_empty_for_unknown_symbol(db_session):
    df = get_price_history(db_session, "GHOST")
    assert df.empty


# --- correlation matrix ---


def test_get_correlation_matrix_df_has_ones_on_diagonal(db_session):
    matrix = get_correlation_matrix_df(db_session, ["AAPL", "MSFT"], window_days=90)
    assert matrix.loc["AAPL", "AAPL"] == 1.0
    assert matrix.loc["MSFT", "MSFT"] == 1.0


def test_get_correlation_matrix_df_is_symmetric(db_session):
    db_session.add(StockCorrelation(symbol_a="AAPL", symbol_b="MSFT", period_end=date(2026, 7, 1), window_days=90, correlation=0.75, observation_count=90))
    db_session.commit()

    matrix = get_correlation_matrix_df(db_session, ["AAPL", "MSFT"], window_days=90)
    assert matrix.loc["AAPL", "MSFT"] == 0.75
    assert matrix.loc["MSFT", "AAPL"] == 0.75


def test_get_correlation_matrix_df_missing_pair_is_nan_not_zero(db_session):
    """The real bug this test exists to catch: a pair with NO stored
    correlation must be NaN ('unknown'), not a silently false 0.0
    ('these move in exactly zero relation to each other') — same bug
    class already fixed once in risk/engine.py's portfolio concentration."""
    db_session.add(StockCorrelation(symbol_a="AAPL", symbol_b="MSFT", period_end=date(2026, 7, 1), window_days=90, correlation=0.75, observation_count=90))
    db_session.commit()

    # GOOGL has no stored correlation with either AAPL or MSFT at all.
    matrix = get_correlation_matrix_df(db_session, ["AAPL", "MSFT", "GOOGL"], window_days=90)
    assert pd.isna(matrix.loc["AAPL", "GOOGL"])
    assert pd.isna(matrix.loc["GOOGL", "MSFT"])
    assert matrix.loc["AAPL", "MSFT"] == 0.75  # the one pair that DOES exist is unaffected


# --- forecast series ---


def test_get_forecast_series_groups_by_model(db_session):
    as_of = date(2026, 7, 1)
    db_session.add(PriceForecast(symbol="AAPL", model_name="naive", as_of_date=as_of, target_date=date(2026, 7, 5), horizon_days=4, predicted_value=200.0))
    db_session.add(PriceForecast(symbol="AAPL", model_name="naive", as_of_date=as_of, target_date=date(2026, 7, 6), horizon_days=5, predicted_value=201.0))
    db_session.add(PriceForecast(symbol="AAPL", model_name="arima", as_of_date=as_of, target_date=date(2026, 7, 5), horizon_days=4, predicted_value=205.0))
    db_session.commit()

    series = get_forecast_series(db_session, "AAPL")
    assert set(series.keys()) == {"naive", "arima"}
    assert len(series["naive"]) == 2
    assert series["naive"].iloc[0] == 200.0


def test_get_forecast_series_empty_for_unknown_symbol(db_session):
    assert get_forecast_series(db_session, "GHOST") == {}


# --- risk table ---


def test_get_risk_table_one_row_per_symbol(db_session):
    db_session.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 7, 1), window_days=252, metric_name="volatility", value=0.3))
    db_session.add(RiskMetric(symbol="MSFT", as_of_date=date(2026, 7, 1), window_days=252, metric_name="volatility", value=0.25))
    db_session.commit()

    table = get_risk_table(db_session, ["AAPL", "MSFT"])
    assert len(table) == 2
    assert set(table["symbol"]) == {"AAPL", "MSFT"}


# --- forecast series with anchor (fixes the disconnected-line chart bug) ---


def test_get_forecast_series_with_anchor_prepends_last_historical_point(db_session):
    _seed_prices(db_session, "AAPL", n=10, start=date(2026, 1, 1))
    as_of = date(2026, 1, 10)  # matches the last seeded price date
    db_session.add(PriceForecast(symbol="AAPL", model_name="naive", as_of_date=as_of, target_date=date(2026, 1, 15), horizon_days=5, predicted_value=200.0))
    db_session.commit()

    anchored = get_forecast_series_with_anchor(db_session, "AAPL")

    assert len(anchored["naive"]) == 2  # anchor point + the one forecast point
    assert anchored["naive"].index[0] == as_of
    assert anchored["naive"].iloc[0] == 109  # the last historical close (100 + 9, per _seed_prices)
    assert anchored["naive"].iloc[1] == 200.0


def test_get_forecast_series_with_anchor_empty_when_no_forecasts(db_session):
    _seed_prices(db_session, "AAPL", n=10)
    assert get_forecast_series_with_anchor(db_session, "AAPL") == {}


def test_get_forecast_series_with_anchor_falls_back_without_price_history(db_session):
    """If there's no price history (shouldn't normally happen, but must not crash),
    fall back to the unanchored series rather than raising."""
    as_of = date(2026, 1, 10)
    db_session.add(PriceForecast(symbol="GHOST", model_name="naive", as_of_date=as_of, target_date=date(2026, 1, 15), horizon_days=5, predicted_value=200.0))
    db_session.commit()

    result = get_forecast_series_with_anchor(db_session, "GHOST")
    assert len(result["naive"]) == 1  # no anchor added, just the raw forecast point


# --- best model lookup (read-only, no recomputation) ---


def test_get_best_model_name_picks_lowest_mae(db_session):
    as_of = date(2026, 7, 1)
    db_session.add(ForecastBacktestResult(symbol="AAPL", model_name="naive", as_of_date=as_of, horizon_days=14, mae=5.0, rmse=6.0, mape=2.0, n_test_points=14))
    db_session.add(ForecastBacktestResult(symbol="AAPL", model_name="arima", as_of_date=as_of, horizon_days=14, mae=3.2, rmse=4.0, mape=1.5, n_test_points=14))
    db_session.commit()

    assert get_best_model_name(db_session, "AAPL") == "arima"


def test_get_best_model_name_none_when_no_backtests(db_session):
    assert get_best_model_name(db_session, "GHOST") is None


# --- forecast bounds with anchor (confidence bands) ---


def test_get_forecast_bounds_with_anchor_includes_confidence_interval(db_session):
    _seed_prices(db_session, "AAPL", n=10, start=date(2026, 1, 1))
    as_of = date(2026, 1, 10)
    db_session.add(PriceForecast(
        symbol="AAPL", model_name="arima", as_of_date=as_of, target_date=date(2026, 1, 15),
        horizon_days=5, predicted_value=200.0, lower_bound=190.0, upper_bound=210.0,
    ))
    db_session.commit()

    bounds = get_forecast_bounds_with_anchor(db_session, "AAPL")

    df = bounds["arima"]
    assert len(df) == 2  # anchor + one forecast point
    last_row = df.iloc[-1]
    assert last_row["predicted_value"] == 200.0
    assert last_row["lower_bound"] == 190.0
    assert last_row["upper_bound"] == 210.0


def test_get_forecast_bounds_with_anchor_anchor_row_pinches_to_a_point(db_session):
    """The anchor row should use the SAME value for predicted/lower/upper —
    a zero-width band at 'today', not an arbitrary starting spread."""
    _seed_prices(db_session, "AAPL", n=10, start=date(2026, 1, 1))
    as_of = date(2026, 1, 10)
    db_session.add(PriceForecast(
        symbol="AAPL", model_name="arima", as_of_date=as_of, target_date=date(2026, 1, 15),
        horizon_days=5, predicted_value=200.0, lower_bound=190.0, upper_bound=210.0,
    ))
    db_session.commit()

    bounds = get_forecast_bounds_with_anchor(db_session, "AAPL")
    anchor_row = bounds["arima"].iloc[0]
    assert anchor_row["predicted_value"] == anchor_row["lower_bound"] == anchor_row["upper_bound"] == 109


def test_get_forecast_bounds_with_anchor_nan_bounds_for_models_without_ci(db_session):
    """naive/drift/ets/ensemble/nhits don't compute a CI — bounds should be
    NaN (missing), not silently zero or some other misleading placeholder."""
    _seed_prices(db_session, "AAPL", n=10, start=date(2026, 1, 1))
    as_of = date(2026, 1, 10)
    db_session.add(PriceForecast(
        symbol="AAPL", model_name="naive", as_of_date=as_of, target_date=date(2026, 1, 15),
        horizon_days=5, predicted_value=200.0, lower_bound=None, upper_bound=None,
    ))
    db_session.commit()

    bounds = get_forecast_bounds_with_anchor(db_session, "AAPL")
    last_row = bounds["naive"].iloc[-1]
    assert pd.isna(last_row["lower_bound"])
    assert pd.isna(last_row["upper_bound"])


def test_get_forecast_bounds_with_anchor_empty_when_no_forecasts(db_session):
    _seed_prices(db_session, "AAPL", n=10)
    assert get_forecast_bounds_with_anchor(db_session, "AAPL") == {}

# --- portfolio snapshot ---

def test_get_portfolio_snapshot_none_with_fewer_than_two_symbols(db_session):
    from dashboard.data_access import get_portfolio_snapshot
    assert get_portfolio_snapshot(db_session, ["AAPL"]) is None


def test_get_portfolio_snapshot_none_when_no_forecasts_exist(db_session):
    from dashboard.data_access import get_portfolio_snapshot
    # AAPL/MSFT have no price history or forecasts seeded at all
    assert get_portfolio_snapshot(db_session, ["AAPL", "MSFT"]) is None


def test_get_portfolio_snapshot_returns_real_weights_when_data_exists(db_session):
    from datetime import timedelta
    import numpy as np
    from database.models.price import PriceBar
    from dashboard.data_access import get_portfolio_snapshot

    rng = np.random.RandomState(0)
    start = date(2024, 1, 1)
    for symbol in ["AAPL", "MSFT"]:
        prices = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, 300)))
        for i, p in enumerate(prices):
            d = start + timedelta(days=i)
            db_session.add(PriceBar(symbol=symbol, date=d, open=p, high=p, low=p, close=p, adj_close=p, volume=1_000_000, source="yfinance"))
    db_session.commit()

    last_date = start + timedelta(days=299)
    for symbol in ["AAPL", "MSFT"]:
        db_session.add(PriceForecast(symbol=symbol, model_name="ensemble", as_of_date=last_date,
                                      target_date=last_date + timedelta(days=14), horizon_days=14, predicted_value=105.0))
    db_session.commit()

    result = get_portfolio_snapshot(db_session, ["AAPL", "MSFT"], method="equal_weight")
    assert result is not None
    assert result["weights"].sum() == pytest.approx(1.0)


# --- factor ranking ---

def test_get_factor_ranking_none_with_fewer_than_two_symbols(db_session):
    from dashboard.data_access import get_factor_ranking
    assert get_factor_ranking(db_session, ["AAPL"]) is None


def test_get_factor_ranking_returns_a_ranking_when_data_exists(db_session):
    from dashboard.data_access import get_factor_ranking
    db_session.add(FinancialMetric(symbol="AAPL", period_end=date(2026, 6, 30), period_type="quarterly", metric_name="roe", value=0.3))
    db_session.add(FinancialMetric(symbol="MSFT", period_end=date(2026, 6, 30), period_type="quarterly", metric_name="roe", value=0.1))
    db_session.commit()

    result = get_factor_ranking(db_session, ["AAPL", "MSFT"])
    assert result is not None
    assert len(result["ranking"]) == 2


# --- critic assessment ---

def test_get_critic_assessment_always_returns_a_result(db_session):
    from dashboard.data_access import get_critic_assessment
    # no data at all for this symbol — should still return a structured result
    result = get_critic_assessment(db_session, "AAPL")
    assert "confidence_level" in result
    assert "objections" in result


# --- backtest comparison ---

def test_get_backtest_comparison_none_for_equal_weight_method(db_session):
    from dashboard.data_access import get_backtest_comparison
    assert get_backtest_comparison(db_session, ["AAPL", "MSFT"], method="equal_weight") is None


def test_get_backtest_comparison_none_with_insufficient_history(db_session):
    from dashboard.data_access import get_backtest_comparison
    # no price history seeded at all
    assert get_backtest_comparison(db_session, ["AAPL", "MSFT"], method="max_sharpe") is None


def test_get_backtest_comparison_runs_with_enough_history(db_session):
    from datetime import timedelta
    import numpy as np
    from database.models.price import PriceBar
    from dashboard.data_access import get_backtest_comparison

    rng = np.random.RandomState(1)
    start = date(2023, 1, 1)
    for symbol in ["AAPL", "MSFT"]:
        prices = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, 400)))
        for i, p in enumerate(prices):
            d = start + timedelta(days=i)
            if d.weekday() >= 5:
                continue
            db_session.add(PriceBar(symbol=symbol, date=d, open=p, high=p, low=p, close=p, adj_close=p, volume=1_000_000, source="yfinance"))
    db_session.commit()

    result = get_backtest_comparison(db_session, ["AAPL", "MSFT"], method="min_variance", lookback_days=100)
    assert result is not None
    assert "strategy" in result and "baseline" in result