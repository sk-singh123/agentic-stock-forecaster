from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.forecast import PriceForecast
from database.models.risk_metric import RiskMetric
from database.models.screening_result import StockScreeningResult
from database.queries import get_latest_forecasts, get_latest_risk_metrics, get_latest_screening_result
from database.session import Base


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def test_get_latest_risk_metrics_prefers_most_recent_date_and_longer_window(db_session):
    db_session.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 1, 1), window_days=252, metric_name="volatility", value=0.20))
    db_session.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 7, 1), window_days=90, metric_name="volatility", value=0.25))
    db_session.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 7, 1), window_days=90, metric_name="beta", value=1.1))
    db_session.commit()

    result = get_latest_risk_metrics(db_session, "AAPL")
    assert result == {"volatility": 0.25, "beta": 1.1}


def test_get_latest_risk_metrics_empty_for_unknown_symbol(db_session):
    assert get_latest_risk_metrics(db_session, "NOPE") == {}


def test_get_latest_screening_result_returns_most_recent_run(db_session):
    db_session.add(StockScreeningResult(run_id="run1", symbol="AAPL", screened_at=date(2026, 1, 1), passed=False, score=None, data_completeness=0.5, reasons="old reason"))
    db_session.add(StockScreeningResult(run_id="run2", symbol="AAPL", screened_at=date(2026, 7, 1), passed=True, score=0.9, data_completeness=1.0, reasons=""))
    db_session.commit()

    result = get_latest_screening_result(db_session, "AAPL")
    assert result.run_id == "run2"
    assert result.passed is True


def test_get_latest_screening_result_none_for_unknown_symbol(db_session):
    assert get_latest_screening_result(db_session, "NOPE") is None


def test_get_latest_forecasts_returns_final_horizon_per_model(db_session):
    as_of = date(2026, 7, 1)
    db_session.add(PriceForecast(symbol="AAPL", model_name="naive", as_of_date=as_of, target_date=date(2026, 7, 5), horizon_days=3, predicted_value=200.0))
    db_session.add(PriceForecast(symbol="AAPL", model_name="naive", as_of_date=as_of, target_date=date(2026, 7, 10), horizon_days=7, predicted_value=205.0))
    db_session.add(PriceForecast(symbol="AAPL", model_name="arima", as_of_date=as_of, target_date=date(2026, 7, 10), horizon_days=7, predicted_value=210.0))
    db_session.commit()

    result = get_latest_forecasts(db_session, "AAPL")

    assert result["naive"]["horizon_days"] == 7
    assert result["naive"]["predicted_value"] == 205.0
    assert result["arima"]["predicted_value"] == 210.0


def test_get_latest_forecasts_ignores_older_as_of_dates(db_session):
    db_session.add(PriceForecast(symbol="AAPL", model_name="naive", as_of_date=date(2026, 1, 1), target_date=date(2026, 1, 5), horizon_days=4, predicted_value=100.0))
    db_session.add(PriceForecast(symbol="AAPL", model_name="naive", as_of_date=date(2026, 7, 1), target_date=date(2026, 7, 5), horizon_days=4, predicted_value=200.0))
    db_session.commit()

    result = get_latest_forecasts(db_session, "AAPL")
    assert result["naive"]["predicted_value"] == 200.0


def test_get_latest_forecasts_empty_for_unknown_symbol(db_session):
    assert get_latest_forecasts(db_session, "NOPE") == {}