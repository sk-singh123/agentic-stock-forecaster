from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.financial_metric import FinancialMetric
from database.models.screening_result import StockScreeningResult
from database.models.technical_indicator import TechnicalIndicatorValue
from database.session import Base
from screening.criteria import ScreeningCriteria
from screening.screener import StockScreener


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def _add_metric(db, symbol, name, value, period_end=date(2025, 12, 31), period_type="annual"):
    db.add(FinancialMetric(symbol=symbol, period_end=period_end, period_type=period_type, metric_name=name, value=value))


def _add_indicator(db, symbol, name, value, d=date(2026, 7, 1)):
    db.add(TechnicalIndicatorValue(symbol=symbol, date=d, indicator_name=name, value=value))


def _good_metrics(db, symbol="GOOD"):
    _add_metric(db, symbol, "net_margin", 0.25)
    _add_metric(db, symbol, "roe", 0.20)
    _add_metric(db, symbol, "debt_to_equity", 0.5)
    _add_metric(db, symbol, "current_ratio", 2.0)
    _add_metric(db, symbol, "free_cash_flow", 500_000_000.0)
    _add_indicator(db, symbol, "rsi_14", 50.0)


# --- latest-period selection ---


def test_latest_metrics_uses_only_the_most_recent_period(db_session):
    _add_metric(db_session, "AAPL", "net_margin", 0.10, period_end=date(2024, 12, 31))
    _add_metric(db_session, "AAPL", "net_margin", 0.30, period_end=date(2025, 12, 31))
    db_session.commit()

    screener = StockScreener(db_session)
    metrics = screener._latest_metrics("AAPL")
    assert metrics["net_margin"] == 0.30  # newer period wins, old one ignored entirely


def test_latest_indicators_uses_only_the_most_recent_date(db_session):
    _add_indicator(db_session, "AAPL", "rsi_14", 80.0, d=date(2026, 1, 1))
    _add_indicator(db_session, "AAPL", "rsi_14", 45.0, d=date(2026, 7, 1))
    db_session.commit()

    screener = StockScreener(db_session)
    indicators = screener._latest_indicators("AAPL")
    assert indicators["rsi_14"] == 45.0


# --- evaluate: pass / fail / reasons ---


def test_evaluate_passes_symbol_meeting_all_criteria(db_session):
    _good_metrics(db_session)
    db_session.commit()

    screener = StockScreener(db_session)
    result = screener.evaluate("GOOD", ScreeningCriteria())

    assert result.passed is True
    assert result.reasons == []
    assert result.data_completeness == 1.0


def test_evaluate_fails_and_explains_debt_to_equity_violation(db_session):
    _good_metrics(db_session, symbol="BAD")
    # overwrite with a bad debt_to_equity
    row = db_session.query(FinancialMetric).filter_by(symbol="BAD", metric_name="debt_to_equity").one()
    row.value = 5.0
    db_session.commit()

    screener = StockScreener(db_session)
    result = screener.evaluate("BAD", ScreeningCriteria(max_debt_to_equity=2.0))

    assert result.passed is False
    assert any("debt_to_equity" in r for r in result.reasons)


def test_evaluate_treats_missing_data_as_skip_not_failure(db_session):
    # Only net_margin present — everything else missing
    _add_metric(db_session, "PARTIAL", "net_margin", 0.30)
    db_session.commit()

    screener = StockScreener(db_session)
    result = screener.evaluate("PARTIAL", ScreeningCriteria())

    assert result.passed is True  # the one available check passed; rest skipped, not failed
    assert result.data_completeness < 1.0
    assert result.reasons == []


def test_evaluate_symbol_with_zero_data_fails_with_zero_completeness(db_session):
    screener = StockScreener(db_session)
    result = screener.evaluate("GHOST", ScreeningCriteria())

    assert result.passed is False
    assert result.data_completeness == 0.0


def test_evaluate_disabled_criterion_is_not_a_failure_even_with_bad_data(db_session):
    """Regression test: a criterion set to None (disabled) must be skipped,
    not treated as failed, even when the underlying metric value would fail it."""
    _good_metrics(db_session, symbol="EDGE")
    row = db_session.query(FinancialMetric).filter_by(symbol="EDGE", metric_name="debt_to_equity").one()
    row.value = 999.0  # would badly fail a debt_to_equity check if it were active
    db_session.commit()

    screener = StockScreener(db_session)
    criteria = ScreeningCriteria(max_debt_to_equity=None)  # disabled
    result = screener.evaluate("EDGE", criteria)

    assert result.passed is True
    assert not any("debt_to_equity" in r for r in result.reasons)


# --- score_universe ---


def test_score_universe_ranks_better_fundamentals_higher(db_session):
    _add_metric(db_session, "STRONG", "net_margin", 0.30)
    _add_metric(db_session, "STRONG", "roe", 0.25)
    _add_metric(db_session, "STRONG", "debt_to_equity", 0.2)

    _add_metric(db_session, "WEAK", "net_margin", 0.05)
    _add_metric(db_session, "WEAK", "roe", 0.03)
    _add_metric(db_session, "WEAK", "debt_to_equity", 4.0)
    db_session.commit()

    screener = StockScreener(db_session)
    criteria = ScreeningCriteria(min_net_margin=None, min_roe=None, max_debt_to_equity=None,
                                  min_current_ratio=None, require_positive_fcf=False,
                                  min_rsi=None, max_rsi=None)
    results = [screener.evaluate(s, criteria) for s in ["STRONG", "WEAK"]]
    scored = screener.score_universe(results)

    assert scored[0].symbol == "STRONG"
    assert scored[0].score > scored[1].score


def test_score_universe_neutral_fills_missing_metric(db_session):
    _add_metric(db_session, "HAS_DATA", "net_margin", 0.20)
    _add_metric(db_session, "NO_DATA", "roe", 0.20)  # missing net_margin entirely
    db_session.commit()

    screener = StockScreener(db_session)
    criteria = ScreeningCriteria(min_net_margin=None, min_roe=None, max_debt_to_equity=None,
                                  min_current_ratio=None, require_positive_fcf=False,
                                  min_rsi=None, max_rsi=None)
    results = [screener.evaluate(s, criteria) for s in ["HAS_DATA", "NO_DATA"]]
    scored = screener.score_universe(results)  # should not raise despite missing fields

    assert all(r.score is not None for r in scored)


# --- store_results: append-only audit log ---


def test_store_results_is_append_only_across_runs(db_session):
    _good_metrics(db_session)
    db_session.commit()

    screener = StockScreener(db_session)
    criteria = ScreeningCriteria()

    result1 = [screener.evaluate("GOOD", criteria)]
    run_id_1 = screener.store_results(result1)

    result2 = [screener.evaluate("GOOD", criteria)]
    run_id_2 = screener.store_results(result2)

    assert run_id_1 != run_id_2
    all_rows = db_session.query(StockScreeningResult).filter_by(symbol="GOOD").all()
    assert len(all_rows) == 2  # both runs kept, second did NOT overwrite the first