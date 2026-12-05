"""
Tests the PriceBar model's schema in isolation, using an in-memory SQLite
DB rather than requiring a real PostgreSQL connection. Base.metadata is
DB-agnostic, so we can create the same tables against any engine.
"""

from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.price import PriceBar
from database.session import Base


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def test_insert_and_read_price_bar(db_session):
    bar = PriceBar(
        symbol="AAPL",
        date=date(2026, 7, 1),
        open=200.0,
        high=205.0,
        low=199.0,
        close=204.5,
        adj_close=204.5,
        volume=50_000_000,
        source="yfinance",
    )
    db_session.add(bar)
    db_session.commit()

    fetched = db_session.query(PriceBar).filter_by(symbol="AAPL").one()
    assert fetched.close == 204.5
    assert fetched.source == "yfinance"
    assert "AAPL" in repr(fetched)


def test_unique_constraint_blocks_true_duplicates(db_session):
    kwargs = dict(
        symbol="AAPL",
        date=date(2026, 7, 1),
        open=200.0,
        high=205.0,
        low=199.0,
        close=204.5,
        adj_close=204.5,
        volume=50_000_000,
        source="yfinance",
    )
    db_session.add(PriceBar(**kwargs))
    db_session.commit()

    db_session.add(PriceBar(**kwargs))
    with pytest.raises(Exception):  # IntegrityError, dialect-specific
        db_session.commit()
