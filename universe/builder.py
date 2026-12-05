"""
UniverseBuilder: the actual "choose a country, get sector-diversified
top-performing stocks, tell it how many per sector you want" workflow.

Ties together config/market_universe.py's curated candidates and
universe/performance.py's multi-period scoring into one selection step.
Its output — a plain list of symbols — is exactly what every other script
in this project already accepts as positional arguments (run_agent.py,
run_full_pipeline.py, run_portfolio.py, run_factor_ranking.py, etc.), so
running the REST of this project's pipeline on the selected stocks is
just handing that list to those existing scripts, not new machinery.
"""

import logging

from config.market_universe import candidates_for, sectors_for
from universe.performance import compute_multi_period_returns, composite_performance_score

logger = logging.getLogger(__name__)


class InsufficientCandidateDataError(Exception):
    """Raised when too few candidates in a sector have enough price
    history to be ranked at all — never silently returns fewer stocks
    than requested without saying why."""


class UniverseBuilder:
    def __init__(self, db):
        self.db = db

    @staticmethod
    def select_risk_aware(prices, country, sectors, periods, n, cap, preference, as_of=None):
        """Unified exact-N application selector; legacy per-sector CLI remains supported."""
        from screening.selection import select
        return select(prices, country, sectors, periods, n, cap, preference, as_of)

    def score_candidates(self, symbols: list[str], windows_years: list[int] | None = None) -> list[dict]:
        """Multi-period performance score for each symbol, sorted best to
        worst. Symbols with zero usable windows (composite_score is None)
        are sorted to the end, not silently dropped — visible, not hidden."""
        scored = []
        for symbol in symbols:
            perf = compute_multi_period_returns(self.db, symbol, windows_years)
            score = composite_performance_score(perf["returns_by_window"])
            scored.append({**perf, "composite_score": score})
        scored.sort(key=lambda r: (r["composite_score"] is None, -(r["composite_score"] or 0)))
        return scored

    def select_top_per_sector(
        self,
        country: str,
        stocks_per_sector: int | dict[str, int],
        windows_years: list[int] | None = None,
        sectors: list[str] | None = None,
    ) -> dict:
        """
        stocks_per_sector: either a single int applied to every sector, or
        a {sector_name: count} dict for per-sector control (sectors not
        mentioned in the dict default to 0 — excluded entirely, matching
        "I only want N from THESE specific sectors" as a valid use case).
        sectors: restrict to a subset of the country's sectors; None = all.

        Returns {"selected": {sector: [symbols...]}, "flat_list": [...],
        "scores": {symbol: score_dict}, "warnings": [...]} — warnings
        surfaces any sector where fewer candidates were available/scorable
        than requested, rather than silently returning a short list.
        """
        available_sectors = sectors_for(country)
        target_sectors = sectors if sectors is not None else available_sectors
        unknown = set(target_sectors) - set(available_sectors)
        if unknown:
            raise ValueError(f"Unknown sector(s) for {country}: {sorted(unknown)}. Available: {available_sectors}")

        selected: dict[str, list[str]] = {}
        scores: dict[str, dict] = {}
        warnings: list[str] = []

        for sector in target_sectors:
            n_requested = stocks_per_sector if isinstance(stocks_per_sector, int) else stocks_per_sector.get(sector, 0)
            if n_requested <= 0:
                continue

            candidates = candidates_for(country, sector)
            scored = self.score_candidates(candidates, windows_years)
            scorable = [r for r in scored if r["composite_score"] is not None]

            if len(scorable) < n_requested:
                warnings.append(
                    f"{sector}: requested {n_requested} but only {len(scorable)}/{len(candidates)} candidate(s) "
                    f"had enough price history to be scored (collect more price history to widen this, e.g. "
                    f"python scripts/collect_prices.py {' '.join(candidates)} --start <earlier date> --end <today>)."
                )

            top_n = scorable[:n_requested]
            selected[sector] = [r["symbol"] for r in top_n]
            for r in scored:
                scores[r["symbol"]] = r

        flat_list = [s for symbols in selected.values() for s in symbols]
        if not flat_list:
            raise InsufficientCandidateDataError(
                f"No stocks could be selected for {country} — either no sectors had requested counts > 0, "
                f"or no candidates anywhere had enough price history. Collect price history first."
            )

        return {"selected": selected, "flat_list": flat_list, "scores": scores, "warnings": warnings}
