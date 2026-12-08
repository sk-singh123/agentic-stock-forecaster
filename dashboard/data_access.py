"""
Dashboard data access: pure DB queries, DataFrames/dicts out, zero
Streamlit imports. This is what makes it testable — every function here
is exercised with SQLite in tests/unit/test_dashboard_data_access.py,
exactly like every engine before it. dashboard/app.py only calls these
functions and renders their results; it never queries the DB directly.
"""

from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import func
from sqlalchemy.orm import Session

from database.models.backtest_result import ForecastBacktestResult
from database.models.correlation import StockCorrelation
from database.models.forecast import PriceForecast
from database.models.screening_result import StockScreeningResult
from database.queries import (
    get_aggregate_sentiment,
    get_latest_forecasts,
    get_latest_indicators,
    get_latest_metrics,
    get_latest_risk_metrics,
    get_latest_screening_result,
    get_price_series,
    get_recent_news,
)
from forecasting import registry


def get_latest_screening_table(db: Session) -> pd.DataFrame:
    """Every symbol's result from the single most recent screening run (by run_id)."""
    latest_run_id = (
        db.query(StockScreeningResult.run_id)
        .order_by(StockScreeningResult.screened_at.desc())
        .limit(1)
        .scalar()
    )
    if latest_run_id is None:
        return pd.DataFrame(columns=["symbol", "passed", "score", "data_completeness", "reasons"])

    rows = db.query(StockScreeningResult).filter_by(run_id=latest_run_id).all()
    return pd.DataFrame(
        [
            {
                "symbol": r.symbol,
                "passed": r.passed,
                "score": r.score,
                "data_completeness": r.data_completeness,
                "reasons": r.reasons,
            }
            for r in rows
        ]
    ).sort_values("score", ascending=False, na_position="last")


def get_symbol_snapshot(db: Session, symbol: str) -> dict:
    """Everything currently known about one symbol — the dashboard's per-symbol overview panel."""
    return {
        "metrics": get_latest_metrics(db, symbol),
        "indicators": get_latest_indicators(db, symbol),
        "risk": get_latest_risk_metrics(db, symbol),
        "screening": get_latest_screening_result(db, symbol),
        "forecasts": get_latest_forecasts(db, symbol),
    }


def get_price_history(db: Session, symbol: str, lookback_days: int | None = None) -> pd.DataFrame:
    """Price history as a DataFrame with a 'close' column, ready for a line chart."""
    series = get_price_series(db, symbol)
    if lookback_days is not None:
        series = series.tail(lookback_days)
    return series.rename("close").to_frame()


def get_correlation_matrix_df(db: Session, symbols: list[str], window_days: int = 90) -> pd.DataFrame:
    """Symbol x symbol correlation matrix (1.0 on the diagonal), for a heatmap.
    Off-diagonal entries with no stored correlation are NaN (renders as a
    blank cell), not 0.0 — a symbol pair compute_correlations.py hasn't
    been run for yet is 'unknown,' not 'these move in exactly zero relation
    to each other.' Same bug class fixed in risk/engine.py's portfolio
    concentration calculation earlier this project — found here by
    checking for the same np.eye() pattern elsewhere, not by accident."""
    n = len(symbols)
    matrix = pd.DataFrame(np.full((n, n), np.nan), index=symbols, columns=symbols)
    for symbol in symbols:
        matrix.loc[symbol, symbol] = 1.0
    symbol_set = set(symbols)
    rows = db.query(StockCorrelation).filter(StockCorrelation.window_days == window_days).all()
    for r in rows:
        if r.symbol_a in symbol_set and r.symbol_b in symbol_set:
            matrix.loc[r.symbol_a, r.symbol_b] = r.correlation
            matrix.loc[r.symbol_b, r.symbol_a] = r.correlation
    return matrix


def get_forecast_series(db: Session, symbol: str) -> dict[str, pd.Series]:
    """Every model's full forecast curve (all horizons) from the most recent as_of_date —
    unlike get_latest_forecasts (final horizon only), this returns the whole line for plotting."""
    latest_as_of = db.query(func.max(PriceForecast.as_of_date)).filter_by(symbol=symbol).scalar()
    if latest_as_of is None:
        return {}

    rows = db.query(PriceForecast).filter_by(symbol=symbol, as_of_date=latest_as_of).order_by(PriceForecast.target_date).all()
    by_model: dict[str, dict[date, float]] = {}
    for r in rows:
        by_model.setdefault(r.model_name, {})[r.target_date] = r.predicted_value

    return {model_name: pd.Series(points).sort_index() for model_name, points in by_model.items()}


def get_forecast_series_with_anchor(db: Session, symbol: str) -> dict[str, pd.Series]:
    """
    Same as get_forecast_series, but each model's series is prefixed with
    the last known historical (date, close) point. Without this, a plotted
    forecast line starts from thin air at its first future date — visually
    disconnected from the historical price line, rendering as a small
    floating cluster rather than a clear continuation of "where we are now."
    """
    raw = get_forecast_series(db, symbol)
    if not raw:
        return raw

    price_series = get_price_series(db, symbol)
    if price_series.empty:
        return raw

    anchor_date = price_series.index[-1]
    anchor_value = price_series.iloc[-1]
    anchor_point = pd.Series({anchor_date: anchor_value})

    return {model_name: pd.concat([anchor_point, series]).sort_index() for model_name, series in raw.items()}


def get_best_model_name(db: Session, symbol: str) -> str | None:
    """
    The return model with the lowest backtest MAE among ALREADY-STORED results for
    this symbol's most recent as_of_date — a read-only lookup for the
    dashboard, deliberately NOT re-running ForecastingEngine.best_model()
    (which would recompute and re-fit every model just to render a chart).
    """
    latest_as_of = db.query(func.max(ForecastBacktestResult.as_of_date)).filter_by(symbol=symbol).scalar()
    if latest_as_of is None:
        return None
    rows = db.query(ForecastBacktestResult).filter_by(symbol=symbol, as_of_date=latest_as_of).all()
    rows = [r for r in rows if r.model_name in registry.models_for("return")]
    if not rows:
        return None
    return min(rows, key=lambda r: r.mae).model_name


def get_forecast_bounds_with_anchor(db: Session, symbol: str) -> dict[str, pd.DataFrame]:
    """
    Like get_forecast_series_with_anchor, but returns predicted_value,
    lower_bound, and upper_bound as a DataFrame per model — for plotting
    an honest confidence band, not just a falsely-precise point line.

    A row stored without an interval has NaN bounds, and the caller should
    skip drawing a band for it rather than plotting a fake one.

    The anchor row uses the last historical price for ALL THREE columns,
    so a plotted band visually pinches to a single point at "today"
    rather than starting already wide.
    """
    latest_as_of = db.query(func.max(PriceForecast.as_of_date)).filter_by(symbol=symbol).scalar()
    if latest_as_of is None:
        return {}

    rows = (
        db.query(PriceForecast)
        .filter_by(symbol=symbol, as_of_date=latest_as_of)
        .order_by(PriceForecast.target_date)
        .all()
    )
    by_model: dict[str, list[dict]] = {}
    for r in rows:
        by_model.setdefault(r.model_name, []).append(
            {"date": r.target_date, "predicted_value": r.predicted_value, "lower_bound": r.lower_bound, "upper_bound": r.upper_bound}
        )

    price_series = get_price_series(db, symbol)
    anchor_date = price_series.index[-1] if not price_series.empty else None
    anchor_value = price_series.iloc[-1] if not price_series.empty else None

    result: dict[str, pd.DataFrame] = {}
    for model_name, records in by_model.items():
        df = pd.DataFrame(records).set_index("date").sort_index()
        df = df.astype({"predicted_value": "float64", "lower_bound": "float64", "upper_bound": "float64"})
        if anchor_date is not None:
            anchor_row = pd.DataFrame(
                {"predicted_value": [anchor_value], "lower_bound": [anchor_value], "upper_bound": [anchor_value]},
                index=[anchor_date],
                dtype="float64",
            )
            df = pd.concat([anchor_row, df]).sort_index()
        result[model_name] = df
    return result


def get_risk_table(db: Session, symbols: list[str]) -> pd.DataFrame:
    """One row per symbol, risk metrics as columns — for a comparison table."""
    rows = []
    for symbol in symbols:
        metrics = get_latest_risk_metrics(db, symbol)
        rows.append({"symbol": symbol, **metrics})
    return pd.DataFrame(rows)


def get_news_table(db: Session, symbol: str, days: int = 7) -> pd.DataFrame:
    """Recent scored news articles for one symbol, as a display-ready table."""
    articles = get_recent_news(db, symbol, days=days, scored_only=True)
    if not articles:
        return pd.DataFrame(columns=["published_at", "headline", "source", "sentiment_label", "sentiment_score", "notable"])
    return pd.DataFrame(
        [
            {
                "published_at": a.published_at,
                "headline": a.headline,
                "source": a.source,
                "sentiment_label": a.sentiment_label,
                "sentiment_score": a.sentiment_score,
                "notable": "Yes" if a.is_notable_statement else "",
            }
            for a in articles
        ]
    ).sort_values("published_at", ascending=False)


def get_news_sentiment_summary(db: Session, symbol: str, days: int = 7) -> dict | None:
    """Aggregate sentiment summary for one symbol — thin wrapper for the dashboard,
    same shape as what feeds the RAG explainer (database.queries.get_aggregate_sentiment)."""
    return get_aggregate_sentiment(db, symbol, days=days)

def get_portfolio_snapshot(db: Session, symbols: list[str], method: str = "max_sharpe", max_weight: float = 1.0) -> dict | None:
    """Wraps PortfolioEngine.construct() for the dashboard. Returns None
    (not a fabricated empty portfolio) if there isn't enough data — the
    dashboard shows an explanatory message in that case rather than an
    empty chart that looks like a bug."""
    from portfolio.engine import InsufficientDataError, PortfolioEngine

    if len(symbols) < 2:
        return None
    try:
        return PortfolioEngine(db).construct(symbols, method=method, max_weight=max_weight)
    except (InsufficientDataError, ValueError):
        return None


def get_factor_ranking(db: Session, symbols: list[str], weights: dict[str, float] | None = None) -> dict | None:
    """Wraps FactorEngine.rank_universe() for the dashboard."""
    from factors.engine import FactorEngine

    if len(symbols) < 2:
        return None
    try:
        return FactorEngine(db).rank_universe(symbols, weights=weights)
    except ValueError:
        return None


def get_critic_assessment(db: Session, symbol: str) -> dict:
    """Wraps CriticEngine.challenge() for the dashboard — always returns a
    result (never None), since the critic works from whatever data exists,
    even if that's very little (in which case incomplete_data itself
    becomes one of the objections it raises)."""
    from critic.engine import CriticEngine

    return CriticEngine(db).challenge(symbol)


def get_backtest_comparison(
    db: Session, symbols: list[str], method: str = "max_sharpe",
    rebalance_freq_days: int = 21, lookback_days: int = 252,
) -> dict | None:
    """Builds an aligned price matrix from stored history and runs
    portfolio.backtest.compare_to_equal_weight(). None if there's too
    little aligned history across the symbols to run even one rebalance —
    the dashboard shows an explanatory message rather than a crash."""
    from portfolio.backtest import compare_to_equal_weight

    if method == "equal_weight" or len(symbols) < 2:
        return None
    series_by_symbol = {s: get_price_series(db, s) for s in symbols}
    series_by_symbol = {s: series for s, series in series_by_symbol.items() if not series.empty}
    if len(series_by_symbol) < 2:
        return None
    prices = pd.DataFrame(series_by_symbol).dropna(how="any")
    try:
        return compare_to_equal_weight(prices, method=method, rebalance_freq_days=rebalance_freq_days, lookback_days=lookback_days)
    except ValueError:
        return None