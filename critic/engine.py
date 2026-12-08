"""
CriticEngine: challenges a symbol's thesis against concrete, already-stored
evidence, and can genuinely downgrade the confidence level a downstream
consumer (dashboard, report, another agent) attaches to it.

WHY THIS IS RULE-BASED, NOT ANOTHER LLM CALL — the deliberate design
choice this module exists to make correctly: an LLM asked to "be
skeptical" or "find the bear case" will always produce SOMETHING, whether
or not the underlying data actually supports it — that's decoration, not
critique (see docs/DESIGN_HISTORY.md). Every objection this engine
raises is instead a deterministic check against a specific number already
computed and stored elsewhere in this project (a forecast's backtested
MAE, a stored risk metric, a screening completeness percentage, a stored
sentiment score) — the SAME data StockExplainer.gather_symbol_data()
already assembles, not a looser or different view of it. Given identical
underlying data, this engine ALWAYS produces the identical objections —
reproducible and auditable, not subject to LLM sampling variance.

WHY THIS GENUINELY CHANGES OUTPUT, NOT JUST ADDS COMMENTARY: `challenge()`
returns a `confidence_level` ("high"/"medium"/"low") computed from the
objections actually raised, not a fixed or decorative field — a caller
(agents/nodes/critic_node.py, scripts/run_critic.py) can and does use this
to gate how a conclusion is presented, e.g. surfacing a visible warning
when confidence drops to "low" rather than silently attaching a critique
nobody reads.

Each objection criterion, and exactly why it's a legitimate concern:

  forecast_dispersion   — the return models' predicted prices for the same
                           horizon disagree by more than a threshold
                           fraction of the current price. Wide disagreement
                           among independently-fit models is real evidence
                           of low predictability, not noise to explain away.
  signal_vs_noise        — the "best" (lowest backtested MAE) model's own
                           predicted move is SMALLER than that same model's
                           historical error. A predicted move smaller than
                           the model's own measured error bar is
                           statistically indistinguishable from that
                           model just being wrong by its usual amount —
                           a real, checkable objection, not a vague one.
  high_volatility        — stored annualized volatility, measured or GARCH-forecast,
                           exceeds a threshold.
  rising_volatility      — the GARCH forecast is well above the past year's volatility,
                           so risk numbers based on the past year understate it.
  tail_risk              — the Monte Carlo 95% CVaR over the next 20 sessions exceeds
                           a threshold.
  large_drawdown_history — stored max_drawdown exceeds a threshold.
  negative_sentiment     — stored aggregate news sentiment is negative
                           beyond a threshold.
  incomplete_data        — the stored screening data_completeness is below
                           a threshold — conclusions built on a metrics
                           table that's mostly missing values deserve less
                           confidence, which is exactly what happened with
                           several NSE symbols in this project's own real
                           usage (14% completeness).

None of these thresholds are claimed to be validated/optimal — they're
reasonable, stated defaults (see DEFAULT_THRESHOLDS), overridable, in the
same spirit as factors/engine.py's category weights being an honest
starting point rather than a backtested scheme.
"""

from database.queries import (
    get_aggregate_sentiment,
    get_backtest_maes,
    get_latest_forecasts,
    get_latest_risk_metrics,
    get_latest_screening_result,
    get_price_series,
    screening_result_to_dict,
)
from forecasting import registry

def currency_symbol(symbol: str) -> str:
    # NSE/BSE tickers are priced in rupees; everything else this project covers is in dollars.
    return "₹" if symbol.upper().endswith((".NS", ".BO")) else "$"


DEFAULT_THRESHOLDS = {
    "forecast_dispersion_pct": 0.03,   # models' predicted-price range exceeds 3% of current price
    "high_volatility": 0.40,           # annualized volatility above 40%
    "rising_volatility_ratio": 1.25,   # GARCH forecast more than 1.25x the past year's volatility
    "tail_loss": 0.20,                 # average simulated loss in the worst 5% of 20-session outcomes above 20%
    "large_max_drawdown": -0.30,       # max_drawdown more negative than -30%
    "negative_sentiment": -0.15,       # mean_sentiment below -0.15 (on a -1..+1 scale)
    "min_data_completeness": 0.50,     # screening completeness below 50%
}

SEVERITY = {
    "forecast_dispersion": "medium",
    "signal_vs_noise": "high",
    "high_volatility": "medium",
    "rising_volatility": "low",
    "tail_risk": "medium",
    "large_drawdown_history": "medium",
    "negative_sentiment": "low",
    "incomplete_data": "high",
}

CONFIDENCE_DOWNGRADE = {"high": 2, "medium": 1, "low": 1}  # points subtracted from a starting score of 3


class CriticEngine:
    def __init__(self, db, thresholds: dict | None = None):
        self.db = db
        self.thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}

    def challenge(self, symbol: str) -> dict:
        """Returns {"symbol", "objections": [...], "confidence_level",
        "confidence_score", "n_objections"}. Each objection is a dict with
        "criterion", "severity", "evidence" (the specific number(s) that
        triggered it), and "explanation" (plain-language, still grounded
        in that same number, not a separate free-form claim)."""
        objections = []

        # Monte Carlo medians aren't opinions about direction, so only return models are compared.
        forecasts = {m: f for m, f in get_latest_forecasts(self.db, symbol).items() if registry.target_of(m) == "return"}
        current_price = self._current_price(symbol)
        if forecasts and current_price is not None:
            objections.extend(self._check_forecast_dispersion(forecasts, current_price, symbol))
            objections.extend(self._check_signal_vs_noise(symbol, forecasts, current_price))

        risk = get_latest_risk_metrics(self.db, symbol)
        objections.extend(self._check_risk(risk))

        news = get_aggregate_sentiment(self.db, symbol, days=7)
        objections.extend(self._check_sentiment(news))

        screening = screening_result_to_dict(get_latest_screening_result(self.db, symbol))
        objections.extend(self._check_data_completeness(screening))

        confidence_score = 3  # starts at "high" (3), downgraded by objections raised
        for obj in objections:
            confidence_score -= CONFIDENCE_DOWNGRADE[obj["severity"]]
        confidence_score = max(confidence_score, 0)
        confidence_level = {3: "high", 2: "medium", 1: "medium", 0: "low"}.get(confidence_score, "low")
        # any single "high"-severity objection alone forces at most "medium" —
        # a single serious red flag shouldn't be diluted by an otherwise-clean picture
        if any(o["severity"] == "high" for o in objections) and confidence_level == "high":
            confidence_level = "medium"

        return {
            "symbol": symbol,
            "objections": objections,
            "confidence_level": confidence_level,
            "confidence_score": confidence_score,
            "n_objections": len(objections),
        }

    def _current_price(self, symbol: str):
        prices = get_price_series(self.db, symbol)
        return None if prices.empty else float(prices.iloc[-1])

    def _check_forecast_dispersion(self, forecasts: dict, current_price: float, symbol: str = "") -> list[dict]:
        cur = currency_symbol(symbol)
        predicted_values = [f["predicted_value"] for f in forecasts.values()]
        if len(predicted_values) < 2:
            return []
        spread = max(predicted_values) - min(predicted_values)
        spread_pct = spread / current_price
        threshold = self.thresholds["forecast_dispersion_pct"]
        if spread_pct <= threshold:
            return []
        return [{
            "criterion": "forecast_dispersion",
            "severity": SEVERITY["forecast_dispersion"],
            "evidence": f"model predictions range from {cur}{min(predicted_values):.2f} to {cur}{max(predicted_values):.2f} "
                        f"({spread_pct:.1%} of current price {cur}{current_price:.2f}, threshold {threshold:.1%})",
            "explanation": "The forecasting models disagree with each other by more than the threshold — "
                           "wide disagreement among independently-fit models is real evidence of low "
                           "predictability, not something to average away.",
        }]

    def _check_signal_vs_noise(self, symbol: str, forecasts: dict, current_price: float) -> list[dict]:
        maes = get_backtest_maes(self.db, symbol, list(forecasts.keys()))
        if not maes:
            return []
        best_model = min(maes, key=maes.get)
        if best_model not in forecasts:
            return []
        predicted_move = abs(forecasts[best_model]["predicted_value"] - current_price)
        best_mae = maes[best_model]
        cur = currency_symbol(symbol)
        if predicted_move >= best_mae:
            return []
        return [{
            "criterion": "signal_vs_noise",
            "severity": SEVERITY["signal_vs_noise"],
            "evidence": f"'{best_model}' (lowest backtested MAE among available models) predicts a "
                        f"{cur}{predicted_move:.2f} move, but its own backtested MAE is {cur}{best_mae:.2f} — "
                        f"the predicted move is SMALLER than this model's typical historical error",
            "explanation": "A predicted move smaller than the model's own measured error bar is "
                           "statistically indistinguishable from the model simply being wrong by its "
                           "usual amount — this forecast may carry no real signal beyond noise.",
        }]

    def _check_risk(self, risk: dict) -> list[dict]:
        objections = []
        measured, forecast = risk.get("volatility"), risk.get("garch_volatility")
        vol = max((v for v in (measured, forecast) if v is not None), default=None)
        if vol is not None and vol > self.thresholds["high_volatility"]:
            objections.append({
                "criterion": "high_volatility",
                "severity": SEVERITY["high_volatility"],
                "evidence": f"{'GARCH-forecast' if vol == forecast else 'measured'} annualized volatility {vol:.1%} exceeds threshold {self.thresholds['high_volatility']:.1%}",
                "explanation": "This symbol's price history shows unusually high volatility relative to "
                               "the threshold — any point forecast carries wider real-world uncertainty than usual.",
            })
        ratio = self.thresholds["rising_volatility_ratio"]
        if measured and forecast and forecast > ratio * measured:
            objections.append({
                "criterion": "rising_volatility",
                "severity": SEVERITY["rising_volatility"],
                "evidence": f"GARCH forecasts {forecast:.1%} annualized volatility against {measured:.1%} measured over "
                            f"the past year ({forecast / measured:.2f}x, threshold {ratio:.2f}x)",
                "explanation": "Volatility is rising, so risk figures taken from the past year understate what's ahead.",
            })
        tail = risk.get("mc_cvar_95")
        if tail is not None and tail > self.thresholds["tail_loss"]:
            objections.append({
                "criterion": "tail_risk",
                "severity": SEVERITY["tail_risk"],
                "evidence": f"Monte Carlo 95% CVaR over 20 sessions is {tail:.1%}, above threshold {self.thresholds['tail_loss']:.1%}",
                "explanation": "In the worst 5% of simulated outcomes the average loss is larger than the threshold. "
                               "The simulation assumes the recent past is a fair guide; a real crisis can be worse.",
            })
        mdd = risk.get("max_drawdown")
        if mdd is not None and mdd < self.thresholds["large_max_drawdown"]:
            objections.append({
                "criterion": "large_drawdown_history",
                "severity": SEVERITY["large_drawdown_history"],
                "evidence": f"max_drawdown {mdd:.1%} is worse than threshold {self.thresholds['large_max_drawdown']:.1%}",
                "explanation": "This symbol has a history of large peak-to-trough declines within the "
                               "measured window — worth weighing against any bullish thesis.",
            })
        return objections

    def _check_sentiment(self, news: dict | None) -> list[dict]:
        if news is None or news.get("mean_sentiment") is None:
            return []
        sentiment = news["mean_sentiment"]
        if sentiment >= self.thresholds["negative_sentiment"]:
            return []
        return [{
            "criterion": "negative_sentiment",
            "severity": SEVERITY["negative_sentiment"],
            "evidence": f"mean news sentiment {sentiment:.2f} is below threshold {self.thresholds['negative_sentiment']:.2f} "
                        f"(based on {news.get('n_articles', '?')} recent article(s))",
            "explanation": "Recent news sentiment for this symbol is measurably negative — a real, "
                           "current signal worth weighing, though sentiment from a handful of articles "
                           "is a noisier signal than the fundamental/risk metrics above.",
        }]

    def _check_data_completeness(self, screening: dict | None) -> list[dict]:
        if screening is None or screening.get("data_completeness") is None:
            return []
        completeness = screening["data_completeness"]
        threshold = self.thresholds["min_data_completeness"]
        if completeness >= threshold:
            return []
        return [{
            "criterion": "incomplete_data",
            "severity": SEVERITY["incomplete_data"],
            "evidence": f"screening data completeness is {completeness:.0%}, below threshold {threshold:.0%}",
            "explanation": "Conclusions about this symbol rest on a financial-metrics table that's "
                           "mostly missing values — treat any composite score or narrative built on "
                           "this data with real caution, not just the usual amount.",
        }]