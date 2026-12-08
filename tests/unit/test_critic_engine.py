from datetime import date, datetime, timedelta, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.backtest_result import ForecastBacktestResult
from database.models.forecast import PriceForecast
from database.models.news_article import NewsArticle
from database.models.price import PriceBar
from database.models.risk_metric import RiskMetric
from database.models.screening_result import StockScreeningResult
from database.session import Base
from critic.engine import CriticEngine


def _db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)()


def _seed_prices(db, symbol, n=100, price=200.0):
    for i in range(n):
        d = date(2026, 1, 1) + timedelta(days=i)
        db.add(PriceBar(symbol=symbol, date=d, open=price, high=price, low=price, close=price,
                         adj_close=price, volume=1_000_000, source="yfinance"))
    db.commit()


def _seed_forecast(db, symbol, model_name, predicted_value, as_of=date(2026, 8, 1)):
    db.add(PriceForecast(symbol=symbol, model_name=model_name, as_of_date=as_of,
                          target_date=as_of + timedelta(days=14), horizon_days=14,
                          predicted_value=predicted_value))
    db.commit()


def _seed_backtest(db, symbol, model_name, mae, as_of=date(2026, 8, 1)):
    db.add(ForecastBacktestResult(symbol=symbol, model_name=model_name, as_of_date=as_of,
                                   horizon_days=14, mae=mae, rmse=mae * 1.2, mape=0.05, n_test_points=30))
    db.commit()


# --- forecast_dispersion --------------------------------------------------

def test_wide_forecast_dispersion_is_flagged():
    db = _db()
    _seed_prices(db, "AAPL", price=200.0)
    _seed_forecast(db, "AAPL", "arima", 205.0)
    _seed_forecast(db, "AAPL", "cnn_lstm", 230.0)  # 25/200 = 12.5% spread, well over 3% threshold

    result = CriticEngine(db).challenge("AAPL")
    criteria = {o["criterion"] for o in result["objections"]}
    assert "forecast_dispersion" in criteria


def test_tight_forecast_agreement_is_not_flagged():
    db = _db()
    _seed_prices(db, "AAPL", price=200.0)
    _seed_forecast(db, "AAPL", "arima", 201.0)
    _seed_forecast(db, "AAPL", "cnn_lstm", 201.5)  # tiny spread

    result = CriticEngine(db).challenge("AAPL")
    criteria = {o["criterion"] for o in result["objections"]}
    assert "forecast_dispersion" not in criteria


# --- signal_vs_noise -------------------------------------------------------

def test_predicted_move_smaller_than_backtested_mae_is_flagged():
    db = _db()
    _seed_prices(db, "AAPL", price=200.0)
    _seed_forecast(db, "AAPL", "arima", 202.0)  # predicted move = $2
    _seed_backtest(db, "AAPL", "arima", mae=14.0)  # historical error $14 >> $2 predicted move

    result = CriticEngine(db).challenge("AAPL")
    criteria = {o["criterion"] for o in result["objections"]}
    assert "signal_vs_noise" in criteria


def test_predicted_move_larger_than_backtested_mae_is_not_flagged():
    db = _db()
    _seed_prices(db, "AAPL", price=200.0)
    _seed_forecast(db, "AAPL", "arima", 230.0)  # predicted move = $30
    _seed_backtest(db, "AAPL", "arima", mae=5.0)  # small historical error vs $30 move

    result = CriticEngine(db).challenge("AAPL")
    criteria = {o["criterion"] for o in result["objections"]}
    assert "signal_vs_noise" not in criteria


# --- risk-based objections --------------------------------------------------

def test_high_volatility_is_flagged():
    db = _db()
    db.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 8, 1), window_days=252,
                       metric_name="volatility", value=0.55))  # above 0.40 default threshold
    db.commit()

    result = CriticEngine(db).challenge("AAPL")
    criteria = {o["criterion"] for o in result["objections"]}
    assert "high_volatility" in criteria


def test_normal_volatility_is_not_flagged():
    db = _db()
    db.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 8, 1), window_days=252,
                       metric_name="volatility", value=0.18))
    db.commit()

    result = CriticEngine(db).challenge("AAPL")
    criteria = {o["criterion"] for o in result["objections"]}
    assert "high_volatility" not in criteria


def test_large_drawdown_is_flagged():
    db = _db()
    db.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 8, 1), window_days=252,
                       metric_name="max_drawdown", value=-0.45))  # worse than -0.30 threshold
    db.commit()

    result = CriticEngine(db).challenge("AAPL")
    criteria = {o["criterion"] for o in result["objections"]}
    assert "large_drawdown_history" in criteria


# --- sentiment ---------------------------------------------------------

def test_negative_sentiment_is_flagged():
    db = _db()
    today = date.today()
    for i in range(3):
        db.add(NewsArticle(symbol="AAPL", url=f"http://example.com/{i}", headline=f"Bad news {i}",
                            published_at=today - timedelta(days=i), source="finnhub",
                            sentiment_score=-0.6, is_notable_statement=False,
                            scored_at=datetime.now(timezone.utc)))
    db.commit()

    result = CriticEngine(db).challenge("AAPL")
    criteria = {o["criterion"] for o in result["objections"]}
    assert "negative_sentiment" in criteria


def test_positive_sentiment_is_not_flagged():
    db = _db()
    today = date.today()
    for i in range(3):
        db.add(NewsArticle(symbol="AAPL", url=f"http://example.com/{i}", headline=f"Good news {i}",
                            published_at=today - timedelta(days=i), source="finnhub",
                            sentiment_score=0.4, is_notable_statement=False,
                            scored_at=datetime.now(timezone.utc)))
    db.commit()

    result = CriticEngine(db).challenge("AAPL")
    criteria = {o["criterion"] for o in result["objections"]}
    assert "negative_sentiment" not in criteria


# --- data completeness -----------------------------------------------------

def test_low_data_completeness_is_flagged():
    db = _db()
    db.add(StockScreeningResult(run_id="test-run", symbol="AAPL", passed=True, score=0.4,
                                 data_completeness=0.14, reasons=""))
    db.commit()

    result = CriticEngine(db).challenge("AAPL")
    criteria = {o["criterion"] for o in result["objections"]}
    assert "incomplete_data" in criteria


def test_high_data_completeness_is_not_flagged():
    db = _db()
    db.add(StockScreeningResult(run_id="test-run", symbol="AAPL", passed=True, score=0.8,
                                 data_completeness=1.0, reasons=""))
    db.commit()

    result = CriticEngine(db).challenge("AAPL")
    criteria = {o["criterion"] for o in result["objections"]}
    assert "incomplete_data" not in criteria


# --- confidence level aggregation -----------------------------------------

def test_no_objections_yields_high_confidence():
    db = _db()
    _seed_prices(db, "AAPL", price=200.0)
    db.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 8, 1), window_days=252, metric_name="volatility", value=0.15))
    db.add(StockScreeningResult(run_id="test-run", symbol="AAPL", passed=True, score=0.9, data_completeness=1.0, reasons=""))
    db.commit()

    result = CriticEngine(db).challenge("AAPL")
    assert result["confidence_level"] == "high"
    assert result["n_objections"] == 0


def test_single_high_severity_objection_caps_confidence_at_medium():
    # incomplete_data is a "high" severity criterion — even with nothing
    # else wrong, one high-severity red flag should prevent "high" confidence.
    db = _db()
    db.add(StockScreeningResult(run_id="test-run", symbol="AAPL", passed=True, score=0.5, data_completeness=0.1, reasons=""))
    db.commit()

    result = CriticEngine(db).challenge("AAPL")
    assert result["confidence_level"] in ("medium", "low")
    assert result["confidence_level"] != "high"


def test_many_objections_yields_low_confidence():
    db = _db()
    _seed_prices(db, "AAPL", price=200.0)
    _seed_forecast(db, "AAPL", "arima", 202.0)
    _seed_forecast(db, "AAPL", "cnn_lstm", 240.0)  # wide dispersion
    _seed_backtest(db, "AAPL", "arima", mae=14.0)  # arima's move ($2) < its own MAE ($14)
    db.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 8, 1), window_days=252, metric_name="volatility", value=0.60))
    db.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 8, 1), window_days=252, metric_name="max_drawdown", value=-0.50))
    db.add(StockScreeningResult(run_id="test-run", symbol="AAPL", passed=True, score=0.3, data_completeness=0.1, reasons=""))
    db.commit()

    result = CriticEngine(db).challenge("AAPL")
    assert result["confidence_level"] == "low"
    assert result["n_objections"] >= 4


# --- every objection is traceable to real evidence, not vague -------------

def test_every_objection_has_concrete_evidence_string():
    db = _db()
    _seed_prices(db, "AAPL", price=200.0)
    _seed_forecast(db, "AAPL", "arima", 202.0)
    _seed_forecast(db, "AAPL", "cnn_lstm", 240.0)
    _seed_backtest(db, "AAPL", "arima", mae=14.0)
    db.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 8, 1), window_days=252, metric_name="volatility", value=0.60))
    db.commit()

    result = CriticEngine(db).challenge("AAPL")
    assert len(result["objections"]) > 0
    for obj in result["objections"]:
        assert obj["evidence"]  # non-empty — every objection cites something specific
        assert any(c.isdigit() for c in obj["evidence"])  # contains an actual number, not just prose


def test_thresholds_are_overridable():
    db = _db()
    db.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 8, 1), window_days=252, metric_name="volatility", value=0.25))
    db.commit()

    default_result = CriticEngine(db).challenge("AAPL")
    strict_result = CriticEngine(db, thresholds={"high_volatility": 0.20}).challenge("AAPL")

    assert not any(o["criterion"] == "high_volatility" for o in default_result["objections"])
    assert any(o["criterion"] == "high_volatility" for o in strict_result["objections"])

def test_rupee_prices_are_not_written_as_dollars():
    from critic.engine import currency_symbol
    assert currency_symbol("TCS.NS") == "₹"
    assert currency_symbol("RELIANCE.BO") == "₹"
    assert currency_symbol("AAPL") == "$"


# --- GARCH volatility and Monte Carlo tail risk -----------------------------

def _seed_risk(db, **metrics):
    for name, value in metrics.items():
        db.add(RiskMetric(symbol="AAPL", as_of_date=date(2026, 8, 1), window_days=252, metric_name=name, value=value))
    db.commit()


def _criteria(db):
    return {o["criterion"]: o for o in CriticEngine(db).challenge("AAPL")["objections"]}


def test_garch_forecast_can_trigger_high_volatility_on_its_own():
    db = _db()
    _seed_risk(db, volatility=0.38, garch_volatility=0.55)
    raised = _criteria(db)
    assert "GARCH-forecast" in raised["high_volatility"]["evidence"]
    assert "1.45x" in raised["rising_volatility"]["evidence"]


def test_steady_volatility_is_not_called_rising():
    db = _db()
    _seed_risk(db, volatility=0.25, garch_volatility=0.27, mc_cvar_95=0.10)
    assert _criteria(db) == {}


def test_large_simulated_tail_loss_is_flagged():
    db = _db()
    _seed_risk(db, volatility=0.25, mc_cvar_95=0.27)
    assert "27.0%" in _criteria(db)["tail_risk"]["evidence"]


def test_monte_carlo_medians_do_not_count_as_forecast_disagreement():
    db = _db()
    _seed_prices(db, "AAPL")
    _seed_forecast(db, "AAPL", "arima", 201.0)
    _seed_forecast(db, "AAPL", "mc_gbm", 240.0)
    assert "forecast_dispersion" not in _criteria(db)


def test_forecasts_stored_by_removed_models_are_ignored():
    db = _db()
    _seed_prices(db, "AAPL")
    _seed_forecast(db, "AAPL", "arima", 201.0)
    _seed_forecast(db, "AAPL", "theta", 260.0)
    assert "forecast_dispersion" not in _criteria(db)
