"""
FactorEngine: cross-sectional multi-factor ranking. Answers "why is NVDA
ranked above AMD" — something pure per-symbol forecasting can't, since a
forecast never compares a symbol against its peers.

Every factor here is computed from data THIS PROJECT ALREADY STORES —
nothing new is collected or fabricated:

  Momentum   — 20/60/120-day price returns (raw price history)
  Value      — pe_ratio, pb_ratio (FinancialMetric, already computed)
  Quality    — roe, roa, gross_margin, operating_margin, debt_to_equity
               (FinancialMetric, already computed)
  Growth     — revenue growth, EPS growth: period-over-period comparison
               computed here for the first time (FinancialLineItem's
               total_revenue, and FinancialMetric's eps_basic, across the
               two most recent periods of the same period_type)
  Low Vol    — volatility, max_drawdown, beta (RiskMetric, already computed)
  Sentiment  — mean news sentiment (database.queries.get_aggregate_sentiment,
               already computed)

EXPLICITLY NOT IMPLEMENTED, not faked as present:
  - EV/EBITDA, FCF yield, earnings yield — all need market cap / enterprise
    value, which this project doesn't compute anywhere (would need shares
    outstanding x price, itself dependent on inconsistently-available
    "shares_outstanding" line items across sources — a real gap, not
    approximated with a guess).
  - Sector/market-cap neutralization — no sector/industry classification is
    collected anywhere in this project. Cross-sectional z-scoring here
    compares a symbol against WHATEVER UNIVERSE YOU PASS IN, which is a
    real but weaker substitute (comparing NVDA against JPM and KO isn't
    sector-neutral) — call out explicitly, don't pretend it's the same thing.

CROSS-SECTIONAL, not absolute: every factor is z-scored against the OTHER
symbols in the SAME call to rank_universe() — "AAPL's momentum z-score is
+0.8" means "AAPL's momentum is 0.8 standard deviations above this
particular universe's mean," not against some fixed historical benchmark.
Re-running with a different symbol list changes every score, by design.

ORIENTATION: some raw metrics need sign-flipping before scoring so
"higher z-score" consistently means "better" across the board — e.g. a
LOWER P/E is conventionally more attractive (cheaper), so pe_ratio is
negated before z-scoring. `LOWER_IS_BETTER` documents exactly which.

MISSING DATA: a symbol missing a specific factor (e.g. no P/E because EPS
was negative) has that factor excluded from its category average — never
zero-filled, which would silently bias the composite toward or away from
that symbol. A symbol missing an ENTIRE category gets `None` for that
category's contribution to the score, not a fabricated zero.

WEIGHTS ARE ARBITRARY, STATED AS SUCH: default category weights are equal
(1.0 each) — this is a reasonable starting point, NOT a validated,
backtested weighting scheme. No claim is made that these weights predict
returns; that would require the kind of ablation study this project's own
principles insist on before claiming an improvement.
"""

import logging

import numpy as np
from sqlalchemy.orm import Session

from database.models.financial_metric import FinancialMetric
from database.models.financial_statement import FinancialLineItem
from database.queries import get_aggregate_sentiment, get_latest_metrics, get_latest_risk_metrics, get_price_series

logger = logging.getLogger(__name__)

MOMENTUM_WINDOWS = {"mom_20d": 20, "mom_60d": 60, "mom_120d": 120}
VALUE_FACTORS = ["pe_ratio", "pb_ratio"]
QUALITY_FACTORS = ["roe", "roa", "gross_margin", "operating_margin", "debt_to_equity"]
GROWTH_FACTORS = ["revenue_growth", "eps_growth"]
LOW_VOL_FACTORS = ["volatility", "max_drawdown", "beta"]
SENTIMENT_FACTORS = ["news_sentiment"]

# Metrics where a LOWER raw value is conventionally "better" — negated
# before z-scoring so every factor's z-score consistently means "higher is
# better" for combination into the composite. Not listed = higher raw
# value is already "better" as-is (e.g. roe, and max_drawdown which is
# already stored as a negative number where closer-to-zero IS numerically
# higher, so no flip needed there).
LOWER_IS_BETTER = {"pe_ratio", "pb_ratio", "debt_to_equity", "volatility", "beta"}

CATEGORIES = {
    "momentum": list(MOMENTUM_WINDOWS),
    "value": VALUE_FACTORS,
    "quality": QUALITY_FACTORS,
    "growth": GROWTH_FACTORS,
    "low_vol": LOW_VOL_FACTORS,
    "sentiment": SENTIMENT_FACTORS,
}

DEFAULT_CATEGORY_WEIGHTS = {
    "momentum": 1.0, "value": 1.0, "quality": 1.0, "growth": 1.0, "low_vol": 1.0, "sentiment": 1.0,
}

WINSORIZE_LIMIT = 3.0  # clip raw z-scores to +/- this before combining, so one outlier symbol can't dominate


class FactorEngine:
    def __init__(self, db: Session):
        self.db = db

    def _momentum_returns(self, symbol: str) -> dict[str, float]:
        prices = get_price_series(self.db, symbol)
        results = {}
        for name, window in MOMENTUM_WINDOWS.items():
            if len(prices) <= window:
                continue  # not enough history — excluded, not fabricated as 0
            results[name] = float(prices.iloc[-1] / prices.iloc[-1 - window] - 1)
        return results

    def _growth_factors(self, symbol: str) -> dict[str, float]:
        results = {}

        revenue_rows = (
            self.db.query(FinancialLineItem)
            .filter_by(symbol=symbol, line_item="total_revenue")
            .order_by(FinancialLineItem.period_type, FinancialLineItem.period_end.desc())
            .all()
        )
        results.update(self._period_over_period_growth(revenue_rows, "revenue_growth"))

        eps_rows = (
            self.db.query(FinancialMetric)
            .filter_by(symbol=symbol, metric_name="eps_basic")
            .order_by(FinancialMetric.period_type, FinancialMetric.period_end.desc())
            .all()
        )
        results.update(self._period_over_period_growth(eps_rows, "eps_growth"))

        return results

    def _period_over_period_growth(self, rows: list, key: str) -> dict[str, float]:
        """Given rows already ordered (period_type, period_end DESC), find the
        most recent two periods of the SAME period_type and compute simple
        growth. Returns {} (not a fabricated 0) if fewer than 2 same-type
        periods exist, or if the prior period's value is 0 (undefined growth)."""
        by_type: dict[str, list] = {}
        for row in rows:
            by_type.setdefault(row.period_type, []).append(row)
        for period_type, type_rows in by_type.items():
            if len(type_rows) >= 2:
                latest, prior = type_rows[0].value, type_rows[1].value
                if prior == 0:
                    continue
                return {key: float((latest - prior) / abs(prior))}
        return {}

    def _raw_factors_for_symbol(self, symbol: str) -> dict[str, float]:
        raw: dict[str, float] = {}
        raw.update(self._momentum_returns(symbol))

        metrics = get_latest_metrics(self.db, symbol)
        for name in VALUE_FACTORS + QUALITY_FACTORS:
            if name in metrics:
                raw[name] = metrics[name]

        raw.update(self._growth_factors(symbol))

        risk = get_latest_risk_metrics(self.db, symbol)
        for name in LOW_VOL_FACTORS:
            if name in risk:
                raw[name] = risk[name]

        sentiment = get_aggregate_sentiment(self.db, symbol)
        if sentiment is not None and sentiment.get("mean_sentiment") is not None:
            raw["news_sentiment"] = sentiment["mean_sentiment"]

        return raw

    def rank_universe(self, symbols: list[str], weights: dict[str, float] | None = None) -> dict:
        """Compute cross-sectional factor scores for every symbol in
        `symbols`, ranked by composite Alpha Score, with full per-category
        attribution. Returns a dict with 'ranking' (list of per-symbol
        results, sorted best-to-worst) and 'universe_size'."""
        weights = weights or DEFAULT_CATEGORY_WEIGHTS
        unknown_categories = set(weights) - set(CATEGORIES)
        if unknown_categories:
            raise ValueError(f"Unknown factor categories in weights: {unknown_categories}. Valid: {list(CATEGORIES)}")

        if len(symbols) < 2:
            raise ValueError(
                f"Cross-sectional ranking needs at least 2 symbols to compare against each other, got {len(symbols)}"
            )

        raw_by_symbol = {s: self._raw_factors_for_symbol(s) for s in symbols}

        # Cross-sectional z-score, per individual factor, across whichever
        # symbols actually have a value for it (not the full universe if
        # some are missing it).
        all_factor_names = [f for factors in CATEGORIES.values() for f in factors]
        z_by_symbol: dict[str, dict[str, float]] = {s: {} for s in symbols}
        for factor_name in all_factor_names:
            values = {s: raw_by_symbol[s][factor_name] for s in symbols if factor_name in raw_by_symbol[s]}
            if len(values) < 2:
                continue  # can't z-score against a single point (or zero points)
            arr = np.array(list(values.values()))
            mean, std = arr.mean(), arr.std()
            if std < 1e-12:
                continue  # every symbol identical on this factor — no discriminating information
            for s, v in values.items():
                z = (v - mean) / std
                if factor_name in LOWER_IS_BETTER:
                    z = -z
                z_by_symbol[s][factor_name] = float(np.clip(z, -WINSORIZE_LIMIT, WINSORIZE_LIMIT))

        ranking = []
        for symbol in symbols:
            category_scores: dict[str, float | None] = {}
            for category, factor_names in CATEGORIES.items():
                available = [z_by_symbol[symbol][f] for f in factor_names if f in z_by_symbol[symbol]]
                category_scores[category] = float(np.mean(available)) if available else None

            composite_terms = [
                weights[cat] * score for cat, score in category_scores.items() if cat in weights and score is not None
            ]
            composite = float(np.sum(composite_terms)) if composite_terms else None

            ranking.append({
                "symbol": symbol,
                "category_scores": category_scores,
                "raw_factors": raw_by_symbol[symbol],
                "composite_score": composite,
                "n_categories_available": sum(1 for v in category_scores.values() if v is not None),
            })

        ranking.sort(key=lambda r: (r["composite_score"] is None, -(r["composite_score"] or 0)))
        return {"ranking": ranking, "universe_size": len(symbols)}