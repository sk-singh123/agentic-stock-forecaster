"""
MetricsEngine: turns raw FinancialLineItem rows into computed FinancialMetric rows.

Responsibilities that don't belong in the pure formulas.py functions:
  - Reconciling the same line item reported by multiple sources (SEC EDGAR
    preferred, yfinance as fallback)
  - Point-in-time price lookups for P/E and P/B (price as of period_end,
    never a later/current price)
  - Persisting results with the same idempotent upsert pattern as every
    other collector in this project
"""

from datetime import date

from sqlalchemy.orm import Session

from database.models.financial_metric import FinancialMetric
from database.models.financial_statement import FinancialLineItem
from database.models.price import PriceBar
from financial_metrics import formulas

# Preference order when the same line item is reported by multiple sources.
# SEC EDGAR is the as-filed, legally authoritative source; yfinance fills gaps.
PREFERRED_SOURCE_ORDER = ["sec_edgar", "yfinance"]


class MetricsEngine:
    def __init__(self, db: Session):
        self.db = db

    def _get_line_items(self, symbol: str, period_end: date, period_type: str) -> dict[str, float]:
        """Reconcile potentially-multiple-source rows into one value per line item."""
        rows = (
            self.db.query(FinancialLineItem)
            .filter_by(symbol=symbol, period_end=period_end, period_type=period_type)
            .all()
        )
        by_item: dict[str, dict[str, float]] = {}
        for row in rows:
            by_item.setdefault(row.line_item, {})[row.source] = row.value

        reconciled: dict[str, float] = {}
        for line_item, by_source in by_item.items():
            for preferred in PREFERRED_SOURCE_ORDER:
                if preferred in by_source:
                    reconciled[line_item] = by_source[preferred]
                    break
            else:
                reconciled[line_item] = next(iter(by_source.values()))
        return reconciled

    def _price_on_or_before(self, symbol: str, as_of: date) -> float | None:
        """The most recent close on or before `as_of` — never a later price (no lookahead)."""
        bar = (
            self.db.query(PriceBar)
            .filter(PriceBar.symbol == symbol, PriceBar.date <= as_of)
            .order_by(PriceBar.date.desc())
            .first()
        )
        return bar.adj_close if bar else None

    def compute_for_period(self, symbol: str, period_end: date, period_type: str) -> dict[str, float]:
        line_items = self._get_line_items(symbol, period_end, period_type)

        results: dict[str, float] = {}
        for name, fn in formulas.METRIC_FUNCTIONS.items():
            value = fn(line_items)
            if value is not None:
                results[name] = value

        price = self._price_on_or_before(symbol, period_end)
        if price is not None:
            eps = results.get("eps_basic")
            if eps:  # excludes both None and 0
                results["pe_ratio"] = price / eps
            bvps = results.get("book_value_per_share")
            if bvps:
                results["pb_ratio"] = price / bvps

        return results

    def compute_and_store_all(self, symbol: str) -> int:
        """Find every period this symbol has line-item data for, compute metrics, store them.

        Optimization: previously issued one SELECT per (period, metric) pair to check
        whether a row already existed before deciding insert-vs-update — for a symbol
        with 8 quarters x 11 metrics that's ~88 round trips for this call alone. Instead,
        every existing FinancialMetric row for this symbol is fetched once up front into
        an in-memory dict, and each metric is upserted against that dict. Same
        insert-or-update behavior and return value, O(1) SELECT instead of O(periods x metrics).
        """
        periods = (
            self.db.query(FinancialLineItem.period_end, FinancialLineItem.period_type)
            .filter_by(symbol=symbol)
            .distinct()
            .all()
        )

        existing_rows = self.db.query(FinancialMetric).filter_by(symbol=symbol).all()
        existing_by_key: dict[tuple, FinancialMetric] = {
            (row.period_end, row.period_type, row.metric_name): row for row in existing_rows
        }

        count = 0
        for period_end, period_type in periods:
            metrics = self.compute_for_period(symbol, period_end, period_type)
            for metric_name, value in metrics.items():
                self._upsert(symbol, period_end, period_type, metric_name, value, existing_by_key)
                count += 1
        self.db.commit()
        return count

    def _upsert(
        self,
        symbol: str,
        period_end: date,
        period_type: str,
        metric_name: str,
        value: float,
        existing_by_key: dict[tuple, FinancialMetric],
    ) -> None:
        if metric_name not in formulas.ALL_METRIC_NAMES:
            raise ValueError(f"'{metric_name}' is not a recognized metric — check formulas.py")

        key = (period_end, period_type, metric_name)
        existing = existing_by_key.get(key)
        if existing:
            existing.value = value
        else:
            new_row = FinancialMetric(
                symbol=symbol,
                period_end=period_end,
                period_type=period_type,
                metric_name=metric_name,
                value=value,
            )
            self.db.add(new_row)
            existing_by_key[key] = new_row  # so a duplicate metric name within this same call updates, not double-inserts