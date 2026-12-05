from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.financial_metric import FinancialMetric
from database.models.technical_indicator import TechnicalIndicatorValue
from database.queries import get_latest_indicators, get_latest_metrics
from database.session import Base


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def test_get_latest_metrics_uses_only_most_recent_period(db_session):
    db_session.add(FinancialMetric(symbol="AAPL", period_end=date(2024, 12, 31), period_type="annual", metric_name="net_margin", value=0.10))
    db_session.add(FinancialMetric(symbol="AAPL", period_end=date(2025, 12, 31), period_type="annual", metric_name="net_margin", value=0.30))
    db_session.commit()

    result = get_latest_metrics(db_session, "AAPL")
    assert result == {"net_margin": 0.30}


def test_get_latest_metrics_returns_empty_dict_for_unknown_symbol(db_session):
    assert get_latest_metrics(db_session, "NOPE") == {}


def test_get_latest_indicators_uses_only_most_recent_date(db_session):
    db_session.add(TechnicalIndicatorValue(symbol="AAPL", date=date(2026, 1, 1), indicator_name="rsi_14", value=80.0))
    db_session.add(TechnicalIndicatorValue(symbol="AAPL", date=date(2026, 7, 1), indicator_name="rsi_14", value=45.0))
    db_session.commit()

    result = get_latest_indicators(db_session, "AAPL")
    assert result == {"rsi_14": 45.0}
