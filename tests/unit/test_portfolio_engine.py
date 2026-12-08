from datetime import date, timedelta

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.forecast import PriceForecast
from database.models.portfolio_allocation import PortfolioAllocation
from database.models.price import PriceBar
from database.session import Base
from portfolio.engine import InsufficientDataError, PortfolioEngine


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def _seed_prices(db, symbol, n=150, seed=0, drift=0.0005, vol=0.015, start=date(2026, 1, 1)):
    returns = np.random.RandomState(seed).normal(drift, vol, n)
    prices = 100 * np.exp(np.cumsum(returns))
    last_date = None
    for i, price in enumerate(prices):
        d = start + timedelta(days=i)
        last_date = d
        db.add(
            PriceBar(
                symbol=symbol, date=d, open=price, high=price, low=price, close=price,
                adj_close=price, volume=1_000_000, source="yfinance",
            )
        )
    db.commit()
    return last_date, float(prices[-1])


def _seed_forecast(db, symbol, model_name, as_of, current_price, predicted_return, horizon_days=14):
    predicted_value = current_price * (1 + predicted_return)
    db.add(
        PriceForecast(
            symbol=symbol, model_name=model_name, as_of_date=as_of,
            target_date=as_of + timedelta(days=horizon_days), horizon_days=horizon_days,
            predicted_value=predicted_value,
        )
    )
    db.commit()


def test_construct_excludes_symbol_missing_forecast(db_session):
    last_date, price_a = _seed_prices(db_session, "AAPL", seed=1)
    _, price_b = _seed_prices(db_session, "MSFT", seed=2)
    _seed_prices(db_session, "GOOGL", seed=3)  # no forecast for this one at all
    _seed_forecast(db_session, "AAPL", "arima", last_date, price_a, predicted_return=0.02)
    _seed_forecast(db_session, "MSFT", "arima", last_date, price_b, predicted_return=0.01)

    engine = PortfolioEngine(db_session)
    result = engine.construct(["AAPL", "MSFT", "GOOGL"], method="equal_weight")

    assert result["excluded_symbols"] == ["GOOGL"]
    assert set(result["weights"].index) == {"AAPL", "MSFT"}


def test_construct_raises_with_fewer_than_two_usable_symbols(db_session):
    last_date, price = _seed_prices(db_session, "AAPL", seed=1)
    _seed_forecast(db_session, "AAPL", "arima", last_date, price, predicted_return=0.02)
    # only one symbol has a forecast at all

    engine = PortfolioEngine(db_session)
    with pytest.raises(InsufficientDataError):
        engine.construct(["AAPL"], method="equal_weight")


def test_expected_return_annualization_is_compounded_not_linear(db_session):
    last_date, price = _seed_prices(db_session, "AAPL", seed=1)
    _seed_prices(db_session, "MSFT", seed=2)
    # A clean, hand-checkable case: +2% over a 14-day horizon.
    _seed_forecast(db_session, "AAPL", "arima", last_date, price, predicted_return=0.02, horizon_days=14)
    _seed_forecast(db_session, "MSFT", "arima", last_date, price, predicted_return=0.001, horizon_days=14)

    engine = PortfolioEngine(db_session)
    returns = engine._expected_returns(["AAPL", "MSFT"], "arima")

    expected_annualized = (1.02) ** (252 / 14) - 1
    linear_annualized = 0.02 * (252 / 14)  # what a (wrong) naive scaling would give
    assert returns["AAPL"] == pytest.approx(expected_annualized, rel=1e-6)
    assert returns["AAPL"] != pytest.approx(linear_annualized, rel=1e-3)  # compounding, not linear scaling


def test_compute_and_store_upserts_without_duplicating(db_session):
    last_date, price = _seed_prices(db_session, "AAPL", seed=1)
    _seed_prices(db_session, "MSFT", seed=2)
    _seed_forecast(db_session, "AAPL", "arima", last_date, price, predicted_return=0.02)
    _seed_forecast(db_session, "MSFT", "arima", last_date, price, predicted_return=0.01)

    engine = PortfolioEngine(db_session)
    result1 = engine.compute_and_store(["AAPL", "MSFT"], method="equal_weight", as_of_date=last_date)
    assert result1["n_stored"] == 2
    assert db_session.query(PortfolioAllocation).count() == 2

    # re-running for the same (method, as_of_date) should UPDATE, not duplicate
    result2 = engine.compute_and_store(["AAPL", "MSFT"], method="equal_weight", as_of_date=last_date)
    assert result2["n_stored"] == 2
    assert db_session.query(PortfolioAllocation).count() == 2  # still 2, not 4


def test_weights_sum_to_one_for_every_strategy(db_session):
    last_date, price_a = _seed_prices(db_session, "AAPL", seed=1, vol=0.01)
    _, price_b = _seed_prices(db_session, "MSFT", seed=2, vol=0.03)
    _, price_c = _seed_prices(db_session, "NVDA", seed=3, vol=0.04)
    _seed_forecast(db_session, "AAPL", "arima", last_date, price_a, predicted_return=0.02)
    _seed_forecast(db_session, "MSFT", "arima", last_date, price_b, predicted_return=0.015)
    _seed_forecast(db_session, "NVDA", "arima", last_date, price_c, predicted_return=0.03)

    engine = PortfolioEngine(db_session)
    for method in ["equal_weight", "min_variance", "max_sharpe", "risk_parity"]:
        result = engine.construct(["AAPL", "MSFT", "NVDA"], method=method)
        assert result["weights"].sum() == pytest.approx(1.0, abs=1e-6), f"{method} weights don't sum to 1"
        assert (result["weights"] >= -1e-9).all(), f"{method} produced a negative (short) weight"


def test_unknown_method_raises(db_session):
    last_date, price = _seed_prices(db_session, "AAPL", seed=1)
    _seed_prices(db_session, "MSFT", seed=2)
    _seed_forecast(db_session, "AAPL", "arima", last_date, price, predicted_return=0.02)
    _seed_forecast(db_session, "MSFT", "arima", last_date, price, predicted_return=0.01)

    engine = PortfolioEngine(db_session)
    with pytest.raises(ValueError, match="Unknown method"):
        engine.construct(["AAPL", "MSFT"], method="not_a_real_strategy")

def test_momentum_needs_no_forecast(db_session):
    last_date, _ = _seed_prices(db_session, "AAPL", seed=1, n=300, drift=0.002)
    _seed_prices(db_session, "MSFT", seed=2, n=300, drift=-0.002)
    _seed_prices(db_session, "NEW", seed=3, n=100)
    result = PortfolioEngine(db_session).construct(["AAPL", "MSFT", "NEW"], "max_sharpe", forecast_model="momentum")
    assert result["excluded_symbols"] == ["NEW"]
    assert result["expected_returns"]["AAPL"] > 0 > result["expected_returns"]["MSFT"]
    assert result["weights"]["AAPL"] > 0.9


def test_covariance_choice_is_respected(db_session):
    for i, symbol in enumerate(("AAPL", "MSFT")):
        _seed_prices(db_session, symbol, seed=i)
    shrunk = PortfolioEngine(db_session)._covariance_matrix(["AAPL", "MSFT"])
    sample = PortfolioEngine(db_session, covariance="sample")._covariance_matrix(["AAPL", "MSFT"])
    assert abs(shrunk.iloc[0, 1]) < abs(sample.iloc[0, 1])
    with pytest.raises(ValueError, match="covariance"):
        PortfolioEngine(db_session, covariance="magic")
