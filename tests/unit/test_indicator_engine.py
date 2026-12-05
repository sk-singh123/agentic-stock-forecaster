from datetime import date, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.price import PriceBar
from database.models.technical_indicator import TechnicalIndicatorValue
from database.session import Base
from technical_indicators.engine import IndicatorEngine


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def _seed_prices(db, symbol="AAPL", n=30, source="yfinance", start_price=100.0):
    base = date(2026, 1, 1)
    for i in range(n):
        price = start_price + i
        db.add(
            PriceBar(
                symbol=symbol,
                date=base + timedelta(days=i),
                open=price,
                high=price + 1,
                low=price - 1,
                close=price,
                adj_close=price,
                volume=1_000_000,
                source=source,
            )
        )
    db.commit()


def test_load_price_frame_prefers_yfinance_over_alpha_vantage(db_session):
    d = date(2026, 1, 1)
    db_session.add(PriceBar(symbol="AAPL", date=d, open=1, high=1, low=1, close=100.0, adj_close=100.0, volume=1, source="alpha_vantage"))
    db_session.add(PriceBar(symbol="AAPL", date=d, open=1, high=1, low=1, close=101.0, adj_close=101.0, volume=1, source="yfinance"))
    db_session.commit()

    engine = IndicatorEngine(db_session)
    frame = engine._load_price_frame("AAPL")

    assert frame.loc[d, "close"] == 101.0  # yfinance wins


def test_compute_and_store_skips_warmup_nans(db_session):
    # 25 days: enough for ema_12/sma_20 to produce real values, nowhere near
    # sma_200's 200-day requirement — this is the actual boundary we're testing.
    _seed_prices(db_session, n=25)

    engine = IndicatorEngine(db_session)
    n = engine.compute_and_store("AAPL")

    stored_names = {
        r.indicator_name
        for r in db_session.query(TechnicalIndicatorValue).filter_by(symbol="AAPL").all()
    }
    assert "sma_200" not in stored_names  # not enough history — correctly never stored
    assert "ema_12" in stored_names       # but shorter-window indicators ARE computable
    assert n > 0


def test_compute_and_store_is_idempotent(db_session):
    _seed_prices(db_session, n=30)

    engine = IndicatorEngine(db_session)
    n1 = engine.compute_and_store("AAPL")
    n2 = engine.compute_and_store("AAPL")

    assert n1 == n2
    # count in DB must equal what one run produced, not double
    assert db_session.query(TechnicalIndicatorValue).count() == n1


def test_compute_and_store_returns_zero_for_symbol_with_no_prices(db_session):
    engine = IndicatorEngine(db_session)
    assert engine.compute_and_store("NOPE") == 0


def test_compute_and_store_updates_on_rerun_with_new_data(db_session):
    _seed_prices(db_session, n=30)
    engine = IndicatorEngine(db_session)
    engine.compute_and_store("AAPL")

    # Add one more day of data and recompute
    last_day = date(2026, 1, 1) + timedelta(days=30)
    db_session.add(PriceBar(symbol="AAPL", date=last_day, open=200, high=201, low=199, close=200.0, adj_close=200.0, volume=1, source="yfinance"))
    db_session.commit()

    n = engine.compute_and_store("AAPL")
    assert n > 0
    latest_sma20 = (
        db_session.query(TechnicalIndicatorValue)
        .filter_by(symbol="AAPL", indicator_name="sma_20", date=last_day)
        .one_or_none()
    )
    assert latest_sma20 is not None