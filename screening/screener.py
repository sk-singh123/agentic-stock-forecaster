"""
StockScreener: two-stage pipeline over stored financial metrics and technical indicators.

Stage 1 (evaluate): rule-based pass/fail per symbol, with explicit reasons
    for every failed criterion. A check is SKIPPED (doesn't count toward
    pass/fail) whenever either the criterion is disabled (threshold=None)
    or the underlying data is missing for this symbol — both are treated
    identically, since neither is evidence of a real weakness.
Stage 2 (score_universe): cross-sectional percentile ranking of everything
    that passed stage 1, combined into one composite score via configurable
    weights. Requires a batch of results — percentiles are relative to peers.
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy.orm import Session

from database.queries import get_latest_indicators, get_latest_metrics
from database.models.screening_result import StockScreeningResult
from screening.criteria import ScreeningCriteria

# metric_name -> (weight, higher_is_better). Weights sum to 1.0 by convention
# (not enforced — a screener with unnormalized weights just produces scores
# outside [0, 1], which is fine, just worth knowing).
SCORE_METRIC_CONFIG: dict[str, tuple[float, bool]] = {
    "net_margin": (0.20, True),
    "roe": (0.20, True),
    "fcf_margin": (0.15, True),
    "current_ratio": (0.10, True),
    "debt_to_equity": (0.15, False),  # lower is better -> percentile gets inverted
    "roa": (0.10, True),
    "gross_margin": (0.10, True),
}


@dataclass
class ScreeningResult:
    symbol: str
    passed: bool
    reasons: list[str] = field(default_factory=list)
    data_completeness: float = 0.0
    metrics_snapshot: dict[str, float] = field(default_factory=dict)
    score: float | None = None  # filled in later by score_universe, if at all


def _min_check(value: float | None, threshold: float | None, label: str) -> tuple[bool | None, str | None]:
    """Skipped (None, None) if the criterion is disabled OR the data is missing — both are non-failures."""
    if threshold is None or value is None:
        return None, None
    ok = value >= threshold
    return ok, (None if ok else f"{label} {value:.4g} below minimum {threshold:.4g}")


def _max_check(value: float | None, threshold: float | None, label: str) -> tuple[bool | None, str | None]:
    if threshold is None or value is None:
        return None, None
    ok = value <= threshold
    return ok, (None if ok else f"{label} {value:.4g} above maximum {threshold:.4g}")


class StockScreener:
    def __init__(self, db: Session):
        self.db = db

    def _latest_metrics(self, symbol: str) -> dict[str, float]:
        """All metrics reported for the single most recent period_end this symbol has."""
        return get_latest_metrics(self.db, symbol)

    def _latest_indicators(self, symbol: str) -> dict[str, float]:
        """All indicators computed for the single most recent date this symbol has."""
        return get_latest_indicators(self.db, symbol)

    def evaluate(self, symbol: str, criteria: ScreeningCriteria) -> ScreeningResult:
        metrics = self._latest_metrics(symbol)
        indicators = self._latest_indicators(symbol)
        combined = {**metrics, **indicators}

        checks: list[tuple[bool | None, str | None]] = [
            _min_check(combined.get("net_margin"), criteria.min_net_margin, "net_margin"),
            _min_check(combined.get("roe"), criteria.min_roe, "roe"),
            _max_check(combined.get("debt_to_equity"), criteria.max_debt_to_equity, "debt_to_equity"),
            _min_check(combined.get("current_ratio"), criteria.min_current_ratio, "current_ratio"),
            _min_check(combined.get("rsi_14"), criteria.min_rsi, "rsi_14"),
            _max_check(combined.get("rsi_14"), criteria.max_rsi, "rsi_14"),
        ]

        if criteria.require_positive_fcf:
            fcf = combined.get("free_cash_flow")
            if fcf is None:
                checks.append((None, None))
            else:
                ok = fcf > 0
                checks.append((ok, None if ok else "free cash flow is negative or zero"))

        results = [c[0] for c in checks]
        reasons = [c[1] for c in checks if c[1]]
        scored_checks = [r for r in results if r is not None]

        passed = all(r is True for r in scored_checks) if scored_checks else False
        data_completeness = len(scored_checks) / len(checks) if checks else 0.0

        return ScreeningResult(
            symbol=symbol,
            passed=passed,
            reasons=reasons,
            data_completeness=data_completeness,
            metrics_snapshot=combined,
        )

    def score_universe(self, results: list[ScreeningResult]) -> list[ScreeningResult]:
        """
        Cross-sectional percentile scoring. Mutates and returns `results` with
        `.score` filled in. Only meaningful across >1 candidate — scoring a
        single result against itself always yields the same percentile.
        """
        if not results:
            return results

        df = pd.DataFrame(
            {name: [r.metrics_snapshot.get(name) for r in results] for name in SCORE_METRIC_CONFIG},
            index=[r.symbol for r in results],
        )

        composite = pd.Series(0.0, index=df.index)
        for name, (weight, higher_is_better) in SCORE_METRIC_CONFIG.items():
            pct = df[name].rank(pct=True)
            if not higher_is_better:
                pct = 1 - pct
            pct = pct.fillna(0.5)  # missing data -> neutral, not punished
            composite += weight * pct

        for r in results:
            r.score = round(float(composite.loc[r.symbol]), 4)

        return sorted(results, key=lambda r: (r.score or 0.0), reverse=True)

    def store_results(self, results: list[ScreeningResult]) -> str:
        """Persist a full screening run as an audit log entry. Returns the run_id."""
        run_id = str(uuid.uuid4())
        screened_at = datetime.now(timezone.utc)
        for r in results:
            self.db.add(
                StockScreeningResult(
                    run_id=run_id,
                    symbol=r.symbol,
                    screened_at=screened_at,
                    passed=r.passed,
                    score=r.score,
                    data_completeness=r.data_completeness,
                    reasons="; ".join(r.reasons),
                )
            )
        self.db.commit()
        return run_id