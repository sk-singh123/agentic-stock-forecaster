from datetime import date, timedelta

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.correlation import StockCorrelation
from database.models.price import PriceBar
from database.models.risk_metric import RiskMetric
from database.session import Base
from risk.engine import RiskEngine


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def _seed_prices(db, symbol, n=300, seed=0, source="yfinance", start=date(2025, 1, 1)):
    returns = np.random.RandomState(seed).normal(0.0003, 0.015, n)
    prices = 100 * np.exp(np.cumsum(returns))
    for i, price in enumerate(prices):
        db.add(
            PriceBar(
                symbol=symbol, date=start + timedelta(days=i),
                open=price, high=price, low=price, close=price, adj_close=price,
                volume=1_000_000, source=source,
            )
        )
    db.commit()


def test_compute_for_symbol_returns_empty_with_insufficient_history(db_session):
    _seed_prices(db_session, "AAPL", n=10)
    engine = RiskEngine(db_session)
    assert engine.compute_for_symbol("AAPL") == {}


def test_compute_for_symbol_returns_sane_metric_values(db_session):
    _seed_prices(db_session, "AAPL", n=300)
    engine = RiskEngine(db_session)
    results = engine.compute_for_symbol("AAPL")

    assert results["volatility"] > 0
    assert results["max_drawdown"] <= 0  # drawdown is always <= 0 by construction
    assert results["var_95"] > 0  # our sign convention: positive = loss magnitude
    assert results["cvar_95"] >= results["var_95"]


def test_compute_for_symbol_includes_beta_when_benchmark_available(db_session):
    _seed_prices(db_session, "AAPL", n=300, seed=1)
    _seed_prices(db_session, "SPY", n=300, seed=2)
    engine = RiskEngine(db_session, benchmark_symbol="SPY")
    results = engine.compute_for_symbol("AAPL")
    assert "beta" in results


def test_compute_for_symbol_omits_beta_without_benchmark_data(db_session):
    _seed_prices(db_session, "AAPL", n=300)
    engine = RiskEngine(db_session, benchmark_symbol="SPY")  # SPY never seeded
    results = engine.compute_for_symbol("AAPL")
    assert "beta" not in results


def test_compute_and_store_persists_and_is_idempotent(db_session):
    _seed_prices(db_session, "AAPL", n=300)
    engine = RiskEngine(db_session)
    n1 = engine.compute_and_store("AAPL")
    n2 = engine.compute_and_store("AAPL")

    assert n1 == n2
    assert db_session.query(RiskMetric).filter_by(symbol="AAPL").count() == n1


def test_compute_and_store_returns_zero_for_insufficient_data(db_session):
    _seed_prices(db_session, "AAPL", n=5)
    engine = RiskEngine(db_session)
    assert engine.compute_and_store("AAPL") == 0


def test_portfolio_concentration_uses_stored_correlations(db_session):
    db_session.add(StockCorrelation(symbol_a="AAPL", symbol_b="MSFT", period_end=date(2026, 1, 1), window_days=90, correlation=0.8, observation_count=90))
    db_session.add(StockCorrelation(symbol_a="AAPL", symbol_b="GOOGL", period_end=date(2026, 1, 1), window_days=90, correlation=0.2, observation_count=90))
    db_session.add(StockCorrelation(symbol_a="GOOGL", symbol_b="MSFT", period_end=date(2026, 1, 1), window_days=90, correlation=0.4, observation_count=90))
    db_session.commit()

    engine = RiskEngine(db_session)
    result = engine.compute_portfolio_concentration(["AAPL", "MSFT", "GOOGL"], correlation_window_days=90)

    assert result == pytest.approx((0.8 + 0.2 + 0.4) / 3)


def test_portfolio_concentration_none_for_single_symbol(db_session):
    engine = RiskEngine(db_session)
    assert engine.compute_portfolio_concentration(["AAPL"]) is None


def test_portfolio_concentration_none_when_no_correlations_stored():
    """The actual bug this test exists to catch: with NO stored
    StockCorrelation rows for this symbol combination at all (e.g.
    compute_correlations.py was run for a different symbol set, never
    this one), the result must be None ("unknown"), not a silently
    computed 0.0 ("these move in exactly zero relation to each other" —
    a specific, false claim). Reproduces the real scenario: JPM/XOM/KO/NVDA
    risk metrics were computed, but compute_correlations.py was never run
    for that exact combination."""
    engine_ = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine_)
    db = sessionmaker(bind=engine_)()

    engine = RiskEngine(db)
    result = engine.compute_portfolio_concentration(["JPM", "XOM", "KO", "NVDA"], correlation_window_days=90)
    assert result is None


def test_portfolio_concentration_averages_only_available_pairs():
    """Partial data: some pairs have stored correlations, others don't.
    The average should reflect ONLY the pairs that exist, not be dragged
    toward zero by the missing ones."""
    engine_ = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine_)
    db = sessionmaker(bind=engine_)()

    # Only AAPL-MSFT has a stored correlation; AAPL-GOOGL and MSFT-GOOGL do not.
    db.add(StockCorrelation(symbol_a="AAPL", symbol_b="MSFT", period_end=date(2026, 1, 1), window_days=90, correlation=0.75, observation_count=90))
    db.commit()

    engine = RiskEngine(db)
    result = engine.compute_portfolio_concentration(["AAPL", "MSFT", "GOOGL"], correlation_window_days=90)
    assert result == pytest.approx(0.75)  # NOT (0.75 + 0 + 0) / 3 = 0.25, which the old buggy version would have given


def test_upsert_rejects_unrecognized_metric_name(db_session):
    _seed_prices(db_session, "AAPL", n=300)
    engine = RiskEngine(db_session)
    with pytest.raises(ValueError, match="not a recognized risk metric"):
        engine._upsert("AAPL", date(2026, 1, 1), "made_up_metric", 1.0)

def test_model_based_risk_is_added_and_ordered(db_session):
    _seed_prices(db_session, "AAPL", n=400)
    results = RiskEngine(db_session).compute_for_symbol("AAPL")
    assert results["garch_volatility"] == pytest.approx(0.015 * np.sqrt(252), rel=0.25)
    assert results["mc_var_95"] < results["mc_cvar_95"] < results["mc_cvar_99"] and results["mc_var_95"] < results["mc_var_99"]
    assert 0.3 < results["mc_prob_loss"] < 0.7


def test_short_history_keeps_historical_risk_and_drops_model_risk(db_session):
    _seed_prices(db_session, "AAPL", n=120)
    results = RiskEngine(db_session).compute_for_symbol("AAPL")
    assert "volatility" in results and not any(k.startswith(("garch", "mc_")) for k in results)
