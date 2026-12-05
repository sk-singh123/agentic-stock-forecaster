from datetime import date, timedelta

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from correlation.engine import CorrelationEngine
from database.models.correlation import StockCorrelation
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


def _seed_price_series(db, symbol, prices, start=date(2026, 1, 1), source="yfinance"):
    for i, price in enumerate(prices):
        db.add(
            PriceBar(
                symbol=symbol,
                date=start + timedelta(days=i),
                open=price, high=price, low=price, close=price, adj_close=price,
                volume=1_000_000,
                source=source,
            )
        )
    db.commit()


def _synthetic_prices(seed: int, n: int, start_price: float = 100.0) -> np.ndarray:
    returns = np.random.RandomState(seed).normal(0, 0.01, n)
    return start_price * np.exp(np.cumsum(returns))


def test_perfectly_correlated_prices_yield_correlation_near_1(db_session):
    base = _synthetic_prices(seed=0, n=100)
    _seed_price_series(db_session, "A", base)
    _seed_price_series(db_session, "B", base * 2)  # identical log returns, different scale

    engine = CorrelationEngine(db_session, window_days=100, min_overlap=30)
    n = engine.compute_and_store(["A", "B"])

    assert n == 1
    row = db_session.query(StockCorrelation).one()
    assert row.correlation == pytest.approx(1.0, abs=1e-9)


def test_perfectly_anti_correlated_prices_yield_correlation_near_negative_1(db_session):
    returns = np.random.RandomState(1).normal(0, 0.01, 100)
    prices_a = 100 * np.exp(np.cumsum(returns))
    prices_c = 100 * np.exp(np.cumsum(-returns))  # exact opposite daily returns
    _seed_price_series(db_session, "A", prices_a)
    _seed_price_series(db_session, "C", prices_c)

    engine = CorrelationEngine(db_session, window_days=100, min_overlap=30)
    engine.compute_and_store(["A", "C"])

    row = db_session.query(StockCorrelation).one()
    assert row.correlation == pytest.approx(-1.0, abs=1e-9)


def test_independent_series_correlation_is_weak(db_session):
    _seed_price_series(db_session, "A", _synthetic_prices(seed=10, n=200))
    _seed_price_series(db_session, "D", _synthetic_prices(seed=99, n=200))

    engine = CorrelationEngine(db_session, window_days=200, min_overlap=30)
    engine.compute_and_store(["A", "D"])

    row = db_session.query(StockCorrelation).one()
    assert abs(row.correlation) < 0.3  # not exactly 0, but should be weak for independent noise


def test_pair_is_canonicalized_regardless_of_input_order(db_session):
    base = _synthetic_prices(seed=5, n=60)
    _seed_price_series(db_session, "ZETA", base)
    _seed_price_series(db_session, "ALPHA", base * 1.5)

    engine = CorrelationEngine(db_session, window_days=60, min_overlap=30)
    engine.compute_and_store(["ZETA", "ALPHA"])  # deliberately reversed alphabetically

    row = db_session.query(StockCorrelation).one()
    assert row.symbol_a == "ALPHA"
    assert row.symbol_b == "ZETA"


def test_pair_below_minimum_overlap_is_skipped(db_session):
    _seed_price_series(db_session, "A", _synthetic_prices(seed=0, n=100))
    _seed_price_series(db_session, "SHORT", _synthetic_prices(seed=1, n=5))  # far too little history

    engine = CorrelationEngine(db_session, window_days=100, min_overlap=30)
    n = engine.compute_and_store(["A", "SHORT"])

    assert n == 0
    assert db_session.query(StockCorrelation).count() == 0


def test_window_slicing_ignores_data_outside_the_trailing_window(db_session):
    base = _synthetic_prices(seed=2, n=150)
    _seed_price_series(db_session, "A", base)
    _seed_price_series(db_session, "B", base * 3)

    engine = CorrelationEngine(db_session, window_days=60, min_overlap=30)
    engine.compute_and_store(["A", "B"])
    result_before = db_session.query(StockCorrelation).one().correlation

    # Wreck a price far outside the 60-day trailing window (day 0 of a 150-day series)
    old_row = db_session.query(PriceBar).filter_by(symbol="A", date=date(2026, 1, 1)).one()
    old_row.close = 99999.0
    old_row.adj_close = 99999.0
    db_session.commit()

    engine.compute_and_store(["A", "B"])
    result_after = db_session.query(StockCorrelation).one().correlation

    assert result_before == pytest.approx(result_after, abs=1e-9)


def test_compute_and_store_is_idempotent(db_session):
    base = _synthetic_prices(seed=3, n=60)
    _seed_price_series(db_session, "A", base)
    _seed_price_series(db_session, "B", base * 2)

    engine = CorrelationEngine(db_session, window_days=60, min_overlap=30)
    n1 = engine.compute_and_store(["A", "B"])
    n2 = engine.compute_and_store(["A", "B"])

    assert n1 == n2 == 1
    assert db_session.query(StockCorrelation).count() == 1


def test_get_correlated_pairs_filters_by_threshold(db_session):
    base = _synthetic_prices(seed=4, n=60)
    _seed_price_series(db_session, "A", base)
    _seed_price_series(db_session, "B", base * 2)  # corr ~1.0
    _seed_price_series(db_session, "C", _synthetic_prices(seed=77, n=60))  # weak/independent

    engine = CorrelationEngine(db_session, window_days=60, min_overlap=30)
    engine.compute_and_store(["A", "B", "C"])

    strong_pairs = engine.get_correlated_pairs(threshold=0.9)
    symbols_in_strong_pairs = {s for pair in strong_pairs for s in pair[:2]}
    assert "A" in symbols_in_strong_pairs and "B" in symbols_in_strong_pairs