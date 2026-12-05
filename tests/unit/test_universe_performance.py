from datetime import date, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.price import PriceBar
from database.session import Base
from universe.performance import compute_multi_period_returns, composite_performance_score


def _db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)()


def _seed_prices(db, symbol, n, price_fn):
    start = date(2010, 1, 1)
    for i in range(n):
        d = start + timedelta(days=i)
        p = price_fn(i)
        db.add(PriceBar(symbol=symbol, date=d, open=p, high=p, low=p, close=p, adj_close=p, volume=1_000_000, source="yfinance"))
    db.commit()


# --- hand-checkable CAGR math -----------------------------------------

def test_one_year_return_matches_hand_calculation():
    db = _db()
    # exactly 252 trading days of history: price doubles from start to end
    _seed_prices(db, "AAPL", n=253, price_fn=lambda i: 100.0 if i < 252 else 200.0)

    result = compute_multi_period_returns(db, "AAPL", windows_years=[1])
    # (200/100)^(1/1) - 1 = 1.0 exactly
    assert result["returns_by_window"]["1y"] == pytest.approx(1.0, abs=1e-6)


def test_multi_year_return_is_annualized_not_total():
    db = _db()
    # exactly 3 years (756 trading days): price grows from 100 to 133.1 total
    # (10% annualized compounded over 3 years: 1.1^3 = 1.331)
    n = 3 * 252 + 1
    def price_fn(i):
        return 100.0 if i < n - 1 else 133.1
    _seed_prices(db, "AAPL", n=n, price_fn=price_fn)

    result = compute_multi_period_returns(db, "AAPL", windows_years=[3])
    assert result["returns_by_window"]["3y"] == pytest.approx(0.10, abs=1e-3)


# --- missing windows are excluded, not fabricated ------------------------

def test_insufficient_history_excludes_that_window_only():
    db = _db()
    # only 2 years of history — 1y and shorter should work, 3y/5y/10y should not
    _seed_prices(db, "AAPL", n=2 * 252, price_fn=lambda i: 100.0 + i * 0.05)

    result = compute_multi_period_returns(db, "AAPL", windows_years=[10, 5, 3, 1])
    assert "1y" in result["returns_by_window"]
    assert "3y" not in result["returns_by_window"]
    assert "5y" not in result["returns_by_window"]
    assert "10y" not in result["returns_by_window"]
    assert result["n_windows_available"] == 1
    assert result["n_windows_requested"] == 4


def test_no_history_at_all_returns_empty():
    db = _db()  # AAPL never seeded
    result = compute_multi_period_returns(db, "AAPL", windows_years=[1])
    assert result["returns_by_window"] == {}
    assert result["n_windows_available"] == 0


# --- composite_performance_score ----------------------------------------

def test_composite_score_is_equal_weighted_average_by_default():
    returns = {"1y": 0.10, "3y": 0.20, "5y": 0.30}
    score = composite_performance_score(returns)
    assert score == pytest.approx((0.10 + 0.20 + 0.30) / 3)


def test_composite_score_none_for_empty_windows():
    assert composite_performance_score({}) is None


def test_composite_score_respects_custom_weights():
    returns = {"1y": 0.10, "5y": 0.50}
    equal = composite_performance_score(returns)
    weighted_toward_1y = composite_performance_score(returns, window_weights={"1y": 10.0, "5y": 1.0})
    assert weighted_toward_1y < equal  # pulled toward the lower 1y number, since it's now dominant


def test_composite_score_zero_total_weight_raises():
    returns = {"1y": 0.10}
    with pytest.raises(ValueError, match="sum to zero"):
        composite_performance_score(returns, window_weights={"1y": 0.0})