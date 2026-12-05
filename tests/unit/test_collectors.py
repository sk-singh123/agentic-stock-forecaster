"""
Tests collector logic WITHOUT hitting any real API:
  - `_transform()` static methods are pure functions, fed fabricated
    API-shaped data directly.
  - `collect_and_store()` idempotency is tested via a fake collector
    (fixed `fetch()` return value) against an in-memory SQLite DB.

This is deliberate: network calls are slow, flaky, and rate-limited —
they don't belong in a unit test suite that should run in CI on every commit.
"""

from datetime import date

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from data_collection.sources.alpha_vantage_source import AlphaVantageCollector
from data_collection.sources.base import BaseCollector
from data_collection.sources.yfinance_source import YFinanceCollector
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


# --- yfinance transform ---


def test_yfinance_transform_produces_standard_rows():
    idx = pd.to_datetime(["2026-07-01", "2026-07-02"])
    df = pd.DataFrame(
        {
            "Open": [200.0, 202.0],
            "High": [205.0, 206.0],
            "Low": [199.0, 201.0],
            "Close": [204.5, 205.5],
            "Adj Close": [204.5, 205.5],
            "Volume": [50_000_000, 48_000_000],
        },
        index=idx,
    )

    rows = YFinanceCollector._transform(df, "AAPL")

    assert len(rows) == 2
    assert rows[0]["symbol"] == "AAPL"
    assert rows[0]["date"] == date(2026, 7, 1)
    assert rows[0]["close"] == 204.5
    assert rows[1]["volume"] == 48_000_000


def test_yfinance_transform_handles_empty_dataframe():
    assert YFinanceCollector._transform(pd.DataFrame(), "AAPL") == []


def test_yfinance_transform_falls_back_when_adj_close_missing():
    idx = pd.to_datetime(["2026-07-01"])
    df = pd.DataFrame(
        {"Open": [10.0], "High": [11.0], "Low": [9.0], "Close": [10.5], "Volume": [100]},
        index=idx,
    )
    rows = YFinanceCollector._transform(df, "TEST")
    assert rows[0]["adj_close"] == 10.5  # falls back to close


# --- alpha vantage transform ---


def test_alpha_vantage_transform_filters_date_range():
    raw = {
        "2026-07-01": {
            "1. open": "100",
            "2. high": "105",
            "3. low": "99",
            "4. close": "104",
            "5. adjusted close": "104",
            "6. volume": "1000000",
        },
        "2026-06-01": {  # outside requested range, should be filtered out
            "1. open": "90",
            "2. high": "95",
            "3. low": "89",
            "4. close": "94",
            "5. adjusted close": "94",
            "6. volume": "900000",
        },
    }
    rows = AlphaVantageCollector._transform(raw, "AAPL", date(2026, 7, 1), date(2026, 7, 31))
    assert len(rows) == 1
    assert rows[0]["date"] == date(2026, 7, 1)
    assert rows[0]["close"] == 104.0


# --- upsert idempotency (via a fake collector, no network) ---


class FakeCollector(BaseCollector):
    source_name = "fake"

    def __init__(self, canned_rows):
        self._canned_rows = canned_rows

    def fetch(self, symbol, start, end):
        return self._canned_rows


def test_collect_and_store_is_idempotent(db_session):
    row = {
        "symbol": "AAPL",
        "date": date(2026, 7, 1),
        "open": 200.0,
        "high": 205.0,
        "low": 199.0,
        "close": 204.5,
        "adj_close": 204.5,
        "volume": 50_000_000,
    }
    collector = FakeCollector([row])

    n1 = collector.collect_and_store("AAPL", date(2026, 7, 1), date(2026, 7, 1), db_session)
    n2 = collector.collect_and_store("AAPL", date(2026, 7, 1), date(2026, 7, 1), db_session)

    assert n1 == 1 and n2 == 1
    # Re-running must NOT create a duplicate row
    assert db_session.query(PriceBar).count() == 1


def test_collect_and_store_updates_changed_values(db_session):
    row_v1 = {
        "symbol": "AAPL", "date": date(2026, 7, 1), "open": 200.0, "high": 205.0,
        "low": 199.0, "close": 204.5, "adj_close": 204.5, "volume": 50_000_000,
    }
    row_v2 = {**row_v1, "close": 210.0, "volume": 60_000_000}  # e.g. a correction/restatement

    FakeCollector([row_v1]).collect_and_store("AAPL", date(2026, 7, 1), date(2026, 7, 1), db_session)
    FakeCollector([row_v2]).collect_and_store("AAPL", date(2026, 7, 1), date(2026, 7, 1), db_session)

    stored = db_session.query(PriceBar).filter_by(symbol="AAPL").one()
    assert stored.close == 210.0
    assert stored.volume == 60_000_000


def test_collect_and_store_rejects_malformed_rows(db_session):
    collector = FakeCollector([{"symbol": "AAPL", "date": date(2026, 7, 1)}])  # missing OHLCV keys
    with pytest.raises(ValueError, match="missing required keys"):
        collector.collect_and_store("AAPL", date(2026, 7, 1), date(2026, 7, 1), db_session)
