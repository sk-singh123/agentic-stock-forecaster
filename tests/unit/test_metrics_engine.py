from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.financial_metric import FinancialMetric
from database.models.financial_statement import FinancialLineItem
from database.models.price import PriceBar
from database.session import Base
from financial_metrics.engine import MetricsEngine


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def _add_line_item(db, source, line_item, value, symbol="AAPL", period_end=date(2025, 9, 30), period_type="annual"):
    db.add(
        FinancialLineItem(
            symbol=symbol,
            statement_type="income_statement",
            period_end=period_end,
            period_type=period_type,
            line_item=line_item,
            value=value,
            source=source,
        )
    )


def test_reconciliation_prefers_sec_edgar_over_yfinance(db_session):
    _add_line_item(db_session, "yfinance", "net_income", 100.0)
    _add_line_item(db_session, "sec_edgar", "net_income", 99.5)  # slightly different, as-filed figure
    db_session.commit()

    engine = MetricsEngine(db_session)
    line_items = engine._get_line_items("AAPL", date(2025, 9, 30), "annual")

    assert line_items["net_income"] == 99.5  # sec_edgar wins


def test_reconciliation_falls_back_to_yfinance_when_sec_missing(db_session):
    _add_line_item(db_session, "yfinance", "net_income", 100.0)
    db_session.commit()

    engine = MetricsEngine(db_session)
    line_items = engine._get_line_items("AAPL", date(2025, 9, 30), "annual")

    assert line_items["net_income"] == 100.0


def test_price_on_or_before_never_uses_a_later_price(db_session):
    db_session.add(PriceBar(symbol="AAPL", date=date(2025, 9, 25), open=1, high=1, low=1, close=1, adj_close=190.0, volume=1, source="yfinance"))
    db_session.add(PriceBar(symbol="AAPL", date=date(2025, 10, 5), open=1, high=1, low=1, close=1, adj_close=210.0, volume=1, source="yfinance"))
    db_session.commit()

    engine = MetricsEngine(db_session)
    price = engine._price_on_or_before("AAPL", date(2025, 9, 30))

    assert price == 190.0  # the Oct 5 price must NOT leak backward


def test_compute_for_period_produces_ratios_and_pe(db_session):
    for item, value in [
        ("total_revenue", 1000.0),
        ("gross_profit", 400.0),
        ("net_income", 100.0),
        ("total_equity", 500.0),
        ("shares_outstanding", 50.0),
    ]:
        _add_line_item(db_session, "sec_edgar", item, value)
    db_session.add(PriceBar(symbol="AAPL", date=date(2025, 9, 30), open=1, high=1, low=1, close=1, adj_close=20.0, volume=1, source="yfinance"))
    db_session.commit()

    engine = MetricsEngine(db_session)
    results = engine.compute_for_period("AAPL", date(2025, 9, 30), "annual")

    assert results["gross_margin"] == 0.4
    assert results["net_margin"] == 0.1
    assert results["roe"] == 0.2
    assert results["eps_basic"] == 2.0
    assert results["pe_ratio"] == 10.0  # price 20 / eps 2


def test_compute_and_store_all_is_idempotent(db_session):
    _add_line_item(db_session, "sec_edgar", "total_revenue", 1000.0)
    _add_line_item(db_session, "sec_edgar", "net_income", 100.0)
    db_session.commit()

    engine = MetricsEngine(db_session)
    n1 = engine.compute_and_store_all("AAPL")
    n2 = engine.compute_and_store_all("AAPL")

    assert n1 == n2 == 1  # only net_margin is computable from these two inputs
    assert db_session.query(FinancialMetric).count() == 1
    stored = db_session.query(FinancialMetric).filter_by(metric_name="net_margin").one()
    assert stored.value == 0.1


def test_compute_and_store_all_updates_value_on_rerun_with_new_data(db_session):
    _add_line_item(db_session, "sec_edgar", "total_revenue", 1000.0)
    _add_line_item(db_session, "sec_edgar", "net_income", 100.0)
    db_session.commit()

    engine = MetricsEngine(db_session)
    engine.compute_and_store_all("AAPL")

    # Simulate a restatement: net income revised upward
    row = db_session.query(FinancialLineItem).filter_by(line_item="net_income").one()
    row.value = 150.0
    db_session.commit()

    engine.compute_and_store_all("AAPL")
    stored = db_session.query(FinancialMetric).filter_by(metric_name="net_margin").one()
    assert stored.value == 0.15
