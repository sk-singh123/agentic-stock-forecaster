"""
Pure fact-document construction: structured data (metrics, indicators,
risk, screening, forecasts) -> small natural-language "documents," one
fact per document, for precise retrieval. No DB, no network, no
embeddings here — this module only decides WHAT text gets embedded later.

One document per fact (not one blob per stock) is deliberate: a query
about profitability should retrieve margin facts, not an irrelevant RSI
value diluting the context handed to the LLM.
"""

from critic.engine import currency_symbol
import uuid
from datetime import date

# Fixed namespace so uuid5(NAMESPACE, name) is deterministic across runs —
# this is what makes re-indexing a symbol idempotent in Qdrant (same fact
# always gets the same point ID, so upsert overwrites rather than duplicates).
_NAMESPACE = uuid.UUID("6f1b1a4e-2b1d-4a3a-9c1e-1a2b3c4d5e6f")

# metric_name -> (human label, format kind)
METRIC_DISPLAY: dict[str, tuple[str, str]] = {
    "net_margin": ("net margin", "pct"),
    "operating_margin": ("operating margin", "pct"),
    "gross_margin": ("gross margin", "pct"),
    "roe": ("return on equity", "pct"),
    "roa": ("return on assets", "pct"),
    "current_ratio": ("current ratio", "ratio"),
    "debt_to_equity": ("debt-to-equity ratio", "ratio"),
    "fcf_margin": ("free cash flow margin", "pct"),
    "free_cash_flow": ("free cash flow", "dollars"),
    "book_value_per_share": ("book value per share", "dollars"),
    "eps_basic": ("basic earnings per share", "dollars"),
    "pe_ratio": ("P/E ratio", "ratio"),
    "pb_ratio": ("P/B ratio", "ratio"),
}

INDICATOR_DISPLAY: dict[str, str] = {
    "sma_20": "20-day simple moving average",
    "sma_50": "50-day simple moving average",
    "sma_200": "200-day simple moving average",
    "ema_12": "12-day exponential moving average",
    "ema_26": "26-day exponential moving average",
    "rsi_14": "14-day RSI",
    "macd_line": "MACD line",
    "macd_signal": "MACD signal line",
    "macd_histogram": "MACD histogram",
    "bollinger_upper": "upper Bollinger Band",
    "bollinger_mid": "middle Bollinger Band",
    "bollinger_lower": "lower Bollinger Band",
    "atr_14": "14-day Average True Range",
}

RISK_DISPLAY: dict[str, tuple[str, str]] = {
    "volatility": ("annualized volatility", "pct"),
    "max_drawdown": ("maximum drawdown", "pct"),
    "var_95": ("95% historical Value at Risk", "pct"),
    "cvar_95": ("95% Conditional VaR (Expected Shortfall)", "pct"),
    "sharpe_ratio": ("Sharpe ratio", "ratio"),
    "beta": ("beta relative to the benchmark", "ratio"),
    "garch_volatility": ("GARCH-forecast annualized volatility over the next 20 sessions", "pct"),
    "mc_prob_loss": ("simulated probability of a loss over the next 20 sessions", "pct"),
    "mc_var_95": ("simulated 20-session Value at Risk (95%)", "pct"),
    "mc_cvar_95": ("simulated 20-session Conditional VaR (95%)", "pct"),
    "mc_var_99": ("simulated 20-session Value at Risk (99%)", "pct"),
    "mc_cvar_99": ("simulated 20-session Conditional VaR (99%)", "pct"),
}


def _format_value(value: float, kind: str) -> str:
    if kind == "pct":
        return f"{value:.1%}"
    if kind == "dollars":
        return f"${value:,.2f}"
    return f"{value:.2f}"


def _make_id(symbol: str, category: str, key: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{symbol}:{category}:{key}"))


def _doc(symbol: str, category: str, key: str, text: str) -> dict:
    return {
        "id": _make_id(symbol, category, key),
        "text": text,
        "payload": {"symbol": symbol, "category": category, "key": key, "text": text},
    }


def build_fact_documents(
    symbol: str,
    metrics: dict[str, float] | None = None,
    indicators: dict[str, float] | None = None,
    risk: dict[str, float] | None = None,
    screening: dict | None = None,
    forecasts: dict[str, dict] | None = None,
    backtest_maes: dict[str, float] | None = None,
    news: dict | None = None,
) -> list[dict]:
    """
    Every input is optional and independently None-safe — a symbol with
    only metrics collected so far (no indicators/risk/screening/forecasts/
    news yet) still produces a valid, if smaller, document set.

    `news` (if provided) is the shape returned by
    database.queries.get_aggregate_sentiment: {mean_sentiment, n_articles,
    notable_statements: [{headline, published_at, reason}, ...]}.
    """
    metrics = metrics or {}
    indicators = indicators or {}
    risk = risk or {}
    forecasts = forecasts or {}
    backtest_maes = backtest_maes or {}
    docs: list[dict] = []

    for name, value in metrics.items():
        label, kind = METRIC_DISPLAY.get(name, (name.replace("_", " "), "ratio"))
        text = f"{symbol}'s {label} is {_format_value(value, kind)}."
        docs.append(_doc(symbol, "metric", name, text))

    for name, value in indicators.items():
        label = INDICATOR_DISPLAY.get(name, name.replace("_", " "))
        text = f"{symbol}'s {label} is currently {value:.2f}."
        docs.append(_doc(symbol, "indicator", name, text))

    for name, value in risk.items():
        label, kind = RISK_DISPLAY.get(name, (name.replace("_", " "), "ratio"))
        text = f"{symbol}'s {label} is {_format_value(value, kind)}."
        docs.append(_doc(symbol, "risk", name, text))

    if screening is not None:
        status = "passed" if screening.get("passed") else "did not pass"
        completeness = screening.get("data_completeness", 0.0)
        text = f"{symbol} {status} the stock screening criteria (data completeness {completeness:.0%})."
        docs.append(_doc(symbol, "screening", "status", text))

        reasons = screening.get("reasons")
        if reasons:
            reasons_text = reasons if isinstance(reasons, str) else "; ".join(reasons)
            text2 = f"{symbol} screening notes: {reasons_text}."
            docs.append(_doc(symbol, "screening", "reasons", text2))

        score = screening.get("score")
        if score is not None:
            text3 = f"{symbol} received a composite screening score of {score:.3f} relative to its peers."
            docs.append(_doc(symbol, "screening", "score", text3))

    for model_name, f in forecasts.items():
        mae = backtest_maes.get(model_name)
        cur = currency_symbol(symbol)
        mae_str = f" (backtested MAE of {cur}{mae:.2f})" if mae is not None else ""
        target_date = f["target_date"]
        target_str = target_date.isoformat() if isinstance(target_date, date) else str(target_date)
        as_of = f["as_of_date"]
        as_of_str = as_of.isoformat() if isinstance(as_of, date) else str(as_of)
        text = (
            f"The {model_name} forecasting model{mae_str} predicts {symbol} will reach "
            f"{cur}{f['predicted_value']:.2f} by {target_str}, {f['horizon_days']} trading days "
            f"after {as_of_str}."
        )
        docs.append(_doc(symbol, "forecast", model_name, text))

    if news is not None and news.get("mean_sentiment") is not None:
        n = news["n_articles"]
        mean = news["mean_sentiment"]
        sentiment_word = "positive" if mean > 0.15 else "negative" if mean < -0.15 else "neutral/mixed"
        text = (
            f"Recent news sentiment for {symbol} is {sentiment_word} "
            f"(average score {mean:.2f} on a -1.0 to 1.0 scale, based on {n} recent article(s))."
        )
        docs.append(_doc(symbol, "news", "sentiment", text))

        for i, statement in enumerate(news.get("notable_statements", [])):
            pub_date = statement["published_at"]
            pub_str = pub_date.isoformat() if isinstance(pub_date, date) else str(pub_date)
            text = f"{symbol} notable news ({pub_str}): \"{statement['headline']}\" — {statement['reason']}"
            docs.append(_doc(symbol, "news_notable", str(i), text))

    return docs