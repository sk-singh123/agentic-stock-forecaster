from datetime import date, timedelta

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.financial_metric import FinancialMetric
from database.models.financial_statement import FinancialLineItem
from database.models.price import PriceBar
from database.models.risk_metric import RiskMetric
from database.session import Base
from factors.engine import FactorEngine


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def _seed_prices(db, symbol, n=200, seed=0, drift=0.0005, vol=0.015, start=date(2025, 1, 1)):
    returns = np.random.RandomState(seed).normal(drift, vol, n)
    prices = 100 * np.exp(np.cumsum(returns))
    for i, price in enumerate(prices):
        d = start + timedelta(days=i)
        db.add(PriceBar(symbol=symbol, date=d, open=price, high=price, low=price, close=price,
                         adj_close=price, volume=1_000_000, source="yfinance"))
    db.commit()


def _seed_metrics(db, symbol, period_end, metrics: dict):
    for name, value in metrics.items():
        db.add(FinancialMetric(symbol=symbol, period_end=period_end, period_type="quarterly",
                                metric_name=name, value=value))
    db.commit()


def _seed_revenue_growth(db, symbol, latest_revenue, prior_revenue,
                          latest_end=date(2026, 6, 30), prior_end=date(2026, 3, 31)):
    db.add(FinancialLineItem(symbol=symbol, statement_type="income_statement", period_end=latest_end,
                              period_type="quarterly", line_item="total_revenue", value=latest_revenue, source="yfinance"))
    db.add(FinancialLineItem(symbol=symbol, statement_type="income_statement", period_end=prior_end,
                              period_type="quarterly", line_item="total_revenue", value=prior_revenue, source="yfinance"))
    db.commit()


def _seed_risk(db, symbol, as_of, volatility, max_drawdown, beta):
    for name, value in [("volatility", volatility), ("max_drawdown", max_drawdown), ("beta", beta)]:
        db.add(RiskMetric(symbol=symbol, as_of_date=as_of, window_days=252, metric_name=name, value=value))
    db.commit()


# --- cross-sectional z-scoring correctness ---------------------------

def test_higher_quality_symbol_scores_better_on_quality_category():
    engine_ = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine_)
    db = sessionmaker(bind=engine_)()

    _seed_prices(db, "GOOD", seed=1)
    _seed_prices(db, "BAD", seed=2)
    _seed_metrics(db, "GOOD", date(2026, 6, 30), {"roe": 0.30, "roa": 0.15, "gross_margin": 0.60, "operating_margin": 0.25, "debt_to_equity": 0.2})
    _seed_metrics(db, "BAD", date(2026, 6, 30), {"roe": 0.05, "roa": 0.02, "gross_margin": 0.20, "operating_margin": 0.05, "debt_to_equity": 2.5})

    result = FactorEngine(db).rank_universe(["GOOD", "BAD"])
    scores = {r["symbol"]: r["category_scores"]["quality"] for r in result["ranking"]}
    assert scores["GOOD"] > scores["BAD"]


def test_lower_pe_scores_better_on_value_orientation():
    # Direct test of the sign-flip: a LOWER P/E should produce a HIGHER
    # (better) value z-score, not a lower one — this is the exact thing
    # LOWER_IS_BETTER exists to get right.
    engine_ = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine_)
    db = sessionmaker(bind=engine_)()

    _seed_prices(db, "CHEAP", seed=1)
    _seed_prices(db, "EXPENSIVE", seed=2)
    _seed_metrics(db, "CHEAP", date(2026, 6, 30), {"pe_ratio": 8.0, "pb_ratio": 1.2})
    _seed_metrics(db, "EXPENSIVE", date(2026, 6, 30), {"pe_ratio": 60.0, "pb_ratio": 15.0})

    result = FactorEngine(db).rank_universe(["CHEAP", "EXPENSIVE"])
    scores = {r["symbol"]: r["category_scores"]["value"] for r in result["ranking"]}
    assert scores["CHEAP"] > scores["EXPENSIVE"]


def test_lower_volatility_scores_better_on_low_vol_category():
    engine_ = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine_)
    db = sessionmaker(bind=engine_)()

    _seed_prices(db, "CALM", seed=1)
    _seed_prices(db, "WILD", seed=2)
    _seed_risk(db, "CALM", date(2026, 8, 1), volatility=0.12, max_drawdown=-0.08, beta=0.6)
    _seed_risk(db, "WILD", date(2026, 8, 1), volatility=0.55, max_drawdown=-0.45, beta=2.1)

    result = FactorEngine(db).rank_universe(["CALM", "WILD"])
    scores = {r["symbol"]: r["category_scores"]["low_vol"] for r in result["ranking"]}
    assert scores["CALM"] > scores["WILD"]


def test_positive_revenue_growth_beats_negative():
    engine_ = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine_)
    db = sessionmaker(bind=engine_)()

    _seed_prices(db, "GROWING", seed=1)
    _seed_prices(db, "SHRINKING", seed=2)
    _seed_revenue_growth(db, "GROWING", latest_revenue=1200, prior_revenue=1000)   # +20%
    _seed_revenue_growth(db, "SHRINKING", latest_revenue=800, prior_revenue=1000)  # -20%

    result = FactorEngine(db).rank_universe(["GROWING", "SHRINKING"])
    scores = {r["symbol"]: r["category_scores"]["growth"] for r in result["ranking"]}
    growing_raw = next(r["raw_factors"]["revenue_growth"] for r in result["ranking"] if r["symbol"] == "GROWING")
    assert growing_raw == pytest.approx(0.20, abs=1e-6)
    assert scores["GROWING"] > scores["SHRINKING"]


# --- missing data handling ---------------------------------------------

def test_missing_category_is_none_not_fabricated_zero():
    engine_ = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine_)
    db = sessionmaker(bind=engine_)()

    _seed_prices(db, "HAS_METRICS", seed=1)
    _seed_prices(db, "NO_METRICS", seed=2)
    _seed_metrics(db, "HAS_METRICS", date(2026, 6, 30), {"roe": 0.2})
    # NO_METRICS gets no financial metrics seeded at all — quality category should be None for it.

    result = FactorEngine(db).rank_universe(["HAS_METRICS", "NO_METRICS"])
    no_metrics_row = next(r for r in result["ranking"] if r["symbol"] == "NO_METRICS")
    assert no_metrics_row["category_scores"]["quality"] is None


def test_ranking_requires_at_least_two_symbols():
    engine_ = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine_)
    db = sessionmaker(bind=engine_)()
    with pytest.raises(ValueError, match="at least 2"):
        FactorEngine(db).rank_universe(["ONLY_ONE"])


def test_unknown_category_in_weights_raises():
    engine_ = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine_)
    db = sessionmaker(bind=engine_)()
    _seed_prices(db, "A", seed=1)
    _seed_prices(db, "B", seed=2)
    with pytest.raises(ValueError, match="Unknown factor categories"):
        FactorEngine(db).rank_universe(["A", "B"], weights={"not_a_real_category": 1.0})


# --- ranking order and composite ----------------------------------------

def test_ranking_is_sorted_best_to_worst():
    engine_ = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine_)
    db = sessionmaker(bind=engine_)()

    _seed_prices(db, "STRONG", seed=1)
    _seed_prices(db, "WEAK", seed=2)
    _seed_metrics(db, "STRONG", date(2026, 6, 30), {"roe": 0.35, "roa": 0.18, "pe_ratio": 10.0})
    _seed_metrics(db, "WEAK", date(2026, 6, 30), {"roe": 0.02, "roa": 0.01, "pe_ratio": 80.0})

    result = FactorEngine(db).rank_universe(["STRONG", "WEAK"])
    assert result["ranking"][0]["symbol"] == "STRONG"
    assert result["ranking"][0]["composite_score"] > result["ranking"][1]["composite_score"]


def test_custom_weights_change_the_ranking():
    # A symbol that's strong on quality but weak on momentum should rank
    # differently depending on which category is weighted more heavily —
    # a real, checkable property of the weighting mechanism actually working.
    engine_ = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine_)
    db = sessionmaker(bind=engine_)()

    # QUALITY_STRONG: great fundamentals, but flat/declining price (weak momentum)
    _seed_prices(db, "QUALITY_STRONG", seed=1, drift=-0.0008)
    _seed_metrics(db, "QUALITY_STRONG", date(2026, 6, 30), {"roe": 0.40, "roa": 0.20})
    # MOMENTUM_STRONG: strong price trend, weak fundamentals
    _seed_prices(db, "MOMENTUM_STRONG", seed=2, drift=0.003)
    _seed_metrics(db, "MOMENTUM_STRONG", date(2026, 6, 30), {"roe": 0.03, "roa": 0.01})

    engine = FactorEngine(db)
    quality_weighted = engine.rank_universe(
        ["QUALITY_STRONG", "MOMENTUM_STRONG"],
        weights={"quality": 5.0, "momentum": 0.1},
    )
    momentum_weighted = engine.rank_universe(
        ["QUALITY_STRONG", "MOMENTUM_STRONG"],
        weights={"quality": 0.1, "momentum": 5.0},
    )

    assert quality_weighted["ranking"][0]["symbol"] == "QUALITY_STRONG"
    assert momentum_weighted["ranking"][0]["symbol"] == "MOMENTUM_STRONG"