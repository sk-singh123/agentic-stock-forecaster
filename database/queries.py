"""
Shared "what's the most recent known value" and price reconciliation
query helpers.
"""

from datetime import date as date_type
from datetime import timedelta

import pandas as pd
from sqlalchemy import func
from sqlalchemy.orm import Session

from database.models.financial_metric import FinancialMetric
from database.models.forecast import PriceForecast
from database.models.backtest_result import ForecastBacktestResult
from database.models.news_article import NewsArticle
from database.models.price import PriceBar
from database.models.risk_metric import RiskMetric
from database.models.screening_result import StockScreeningResult
from database.models.technical_indicator import TechnicalIndicatorValue
from forecasting import registry

PREFERRED_SOURCE_ORDER = ["yfinance", "alpha_vantage"]


def get_latest_metrics(db: Session, symbol: str) -> dict[str, float]:
    latest_period = db.query(func.max(FinancialMetric.period_end)).filter_by(symbol=symbol).scalar()
    if latest_period is None:
        return {}
    rows = db.query(FinancialMetric).filter_by(symbol=symbol, period_end=latest_period).all()
    return {r.metric_name: r.value for r in rows}


def get_latest_indicators(db: Session, symbol: str) -> dict[str, float]:
    latest_date = db.query(func.max(TechnicalIndicatorValue.date)).filter_by(symbol=symbol).scalar()
    if latest_date is None:
        return {}
    rows = db.query(TechnicalIndicatorValue).filter_by(symbol=symbol, date=latest_date).all()
    return {r.indicator_name: r.value for r in rows}


def get_reconciled_price_rows(db: Session, symbol: str) -> dict[date_type, PriceBar]:
    rows = db.query(PriceBar).filter_by(symbol=symbol).all()
    by_date: dict = {}
    for row in rows:
        by_date.setdefault(row.date, {})[row.source] = row

    reconciled = {}
    for d, by_source in by_date.items():
        chosen = None
        for preferred in PREFERRED_SOURCE_ORDER:
            if preferred in by_source:
                chosen = by_source[preferred]
                break
        if chosen is None:
            chosen = next(iter(by_source.values()))
        reconciled[d] = chosen
    return reconciled


def get_price_series(db: Session, symbol: str) -> pd.Series:
    reconciled = get_reconciled_price_rows(db, symbol)
    if not reconciled:
        return pd.Series(dtype=float)
    return pd.Series({d: row.adj_close for d, row in reconciled.items()}).sort_index()


def get_price_frame(db: Session, symbol: str) -> pd.DataFrame:
    reconciled = get_reconciled_price_rows(db, symbol)
    if not reconciled:
        return pd.DataFrame(columns=["high", "low", "close"])
    records = [{"date": d, "high": row.high, "low": row.low, "close": row.close} for d, row in reconciled.items()]
    return pd.DataFrame(records).set_index("date").sort_index()


def get_latest_risk_metrics(db: Session, symbol: str) -> dict[str, float]:
    latest = (
        db.query(RiskMetric)
        .filter_by(symbol=symbol)
        .order_by(RiskMetric.as_of_date.desc(), RiskMetric.window_days.desc())
        .first()
    )
    if latest is None:
        return {}
    rows = db.query(RiskMetric).filter_by(symbol=symbol, as_of_date=latest.as_of_date, window_days=latest.window_days).all()
    return {r.metric_name: r.value for r in rows}


def get_latest_screening_result(db: Session, symbol: str) -> StockScreeningResult | None:
    return (
        db.query(StockScreeningResult)
        .filter_by(symbol=symbol)
        .order_by(StockScreeningResult.screened_at.desc())
        .first()
    )


def get_latest_forecasts(db: Session, symbol: str) -> dict[str, dict]:
    latest_as_of = db.query(func.max(PriceForecast.as_of_date)).filter_by(symbol=symbol).scalar()
    if latest_as_of is None:
        return {}
    rows = db.query(PriceForecast).filter_by(symbol=symbol, as_of_date=latest_as_of).all()

    known = set(registry.all_models())  # rows from models this version no longer has are ignored
    by_model: dict[str, PriceForecast] = {}
    for r in rows:
        if r.model_name in known and (r.model_name not in by_model or r.horizon_days > by_model[r.model_name].horizon_days):
            by_model[r.model_name] = r

    return {
        model_name: {
            "as_of_date": r.as_of_date,
            "target_date": r.target_date,
            "horizon_days": r.horizon_days,
            "predicted_value": r.predicted_value,
        }
        for model_name, r in by_model.items()
    }


def get_recent_news(db: Session, symbol: str, days: int = 7, scored_only: bool = True) -> list[NewsArticle]:
    """Articles published in the last `days` days, most recent first.
    scored_only=True (default) excludes articles the sentiment scorer hasn't processed yet."""
    cutoff = date_type.today() - timedelta(days=days)
    query = db.query(NewsArticle).filter(NewsArticle.symbol == symbol, NewsArticle.published_at >= cutoff)
    if scored_only:
        query = query.filter(NewsArticle.scored_at.isnot(None))
    return query.order_by(NewsArticle.published_at.desc()).all()


def get_aggregate_sentiment(db: Session, symbol: str, days: int = 7) -> dict | None:
    """
    Mean sentiment score and any notable-statement articles over the last
    `days` days. None if there are no SCORED articles in that window
    (distinct from zero articles collected — collection and scoring are
    separate phases, see news/engine.py).
    """
    articles = get_recent_news(db, symbol, days=days, scored_only=True)
    if not articles:
        return None

    scores = [a.sentiment_score for a in articles if a.sentiment_score is not None]
    notable = [
        {"headline": a.headline, "published_at": a.published_at, "reason": a.notable_reason}
        for a in articles
        if a.is_notable_statement
    ]
    return {
        "mean_sentiment": sum(scores) / len(scores) if scores else None,
        "n_articles": len(articles),
        "notable_statements": notable,
    }

def screening_result_to_dict(result: StockScreeningResult | None) -> dict | None:
    """Shared shape used by both rag/explainer.py (fact documents for the
    LLM) and critic/engine.py (data-completeness objection check) — kept
    here rather than duplicated or imported cross-module from one or the
    other's "private" internals."""
    if result is None:
        return None
    return {
        "passed": result.passed,
        "data_completeness": result.data_completeness,
        "reasons": result.reasons,
        "score": result.score,
    }


def get_backtest_maes(db: Session, symbol: str, model_names: list[str]) -> dict[str, float]:
    """Most recent backtested MAE per model, for whichever of `model_names`
    have one stored. Shared by rag/explainer.py and critic/engine.py."""
    maes = {}
    for model_name in model_names:
        row = (
            db.query(ForecastBacktestResult)
            .filter_by(symbol=symbol, model_name=model_name)
            .order_by(ForecastBacktestResult.as_of_date.desc())
            .first()
        )
        if row is not None:
            maes[model_name] = row.mae
    return maes