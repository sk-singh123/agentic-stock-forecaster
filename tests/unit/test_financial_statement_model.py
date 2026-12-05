from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.financial_statement import FinancialLineItem
from database.session import Base


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def test_insert_and_read_line_item(db_session):
    item = FinancialLineItem(
        symbol="AAPL",
        statement_type="income_statement",
        period_end=date(2025, 9, 30),
        period_type="annual",
        line_item="net_income",
        value=93_736_000_000.0,
        source="sec_edgar",
    )
    db_session.add(item)
    db_session.commit()

    fetched = db_session.query(FinancialLineItem).filter_by(symbol="AAPL").one()
    assert fetched.line_item == "net_income"
    assert fetched.value == 93_736_000_000.0


def test_unique_constraint_allows_same_line_item_different_sources(db_session):
    """The same fact from two different sources should coexist, not collide."""
    common = dict(
        symbol="AAPL",
        statement_type="income_statement",
        period_end=date(2025, 9, 30),
        period_type="annual",
        line_item="net_income",
        value=93_736_000_000.0,
    )
    db_session.add(FinancialLineItem(**common, source="sec_edgar"))
    db_session.add(FinancialLineItem(**common, source="yfinance"))
    db_session.commit()

    assert db_session.query(FinancialLineItem).filter_by(symbol="AAPL").count() == 2


def test_unique_constraint_blocks_true_duplicates(db_session):
    kwargs = dict(
        symbol="AAPL",
        statement_type="income_statement",
        period_end=date(2025, 9, 30),
        period_type="annual",
        line_item="net_income",
        value=93_736_000_000.0,
        source="sec_edgar",
    )
    db_session.add(FinancialLineItem(**kwargs))
    db_session.commit()

    db_session.add(FinancialLineItem(**kwargs))
    with pytest.raises(Exception):
        db_session.commit()
