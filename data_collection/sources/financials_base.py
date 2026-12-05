"""
Common interface every financial-statement source implements.

Mirrors data_collection/sources/base.py's design (I/O split from transform,
shared portable upsert) but for EAV-shaped financial line items instead of
OHLCV price bars — the row shape is different enough to warrant its own
base class rather than shoehorning both into one.
"""

from abc import ABC, abstractmethod
from typing import Any

from sqlalchemy.orm import Session

from database.models.financial_statement import (
    CANONICAL_LINE_ITEMS,
    PERIOD_TYPES,
    STATEMENT_TYPES,
    FinancialLineItem,
)

REQUIRED_ROW_KEYS = {"symbol", "statement_type", "period_end", "period_type", "line_item", "value"}


class BaseFinancialsCollector(ABC):
    source_name: str

    @abstractmethod
    def fetch(self, symbol: str) -> list[dict[str, Any]]:
        """
        Return one dict per (statement, period, line item) with keys:
        symbol, statement_type, period_end, period_type, line_item, value,
        and optionally filed_date.
        """
        raise NotImplementedError

    def collect_and_store(self, symbol: str, db: Session) -> int:
        """Optimization: existing FinancialLineItem rows for this (symbol, source) are
        loaded once into memory before the loop, instead of one existence-check SELECT
        per line item — a single collection run covers every statement x period x line
        item combination, easily 50-100+ rows."""
        rows = self.fetch(symbol)
        if not rows:
            return 0

        for row in rows:
            self._validate(row)

        existing_rows = db.query(FinancialLineItem).filter_by(symbol=symbol, source=self.source_name).all()
        existing_by_key = {
            (r.statement_type, r.period_end, r.period_type, r.line_item): r for r in existing_rows
        }

        for row in rows:
            self._upsert(db, row, existing_by_key)
        db.commit()
        return len(rows)

    @staticmethod
    def _validate(row: dict[str, Any]) -> None:
        missing = REQUIRED_ROW_KEYS - row.keys()
        if missing:
            raise ValueError(f"Row missing required keys {missing}: {row}")
        if row["statement_type"] not in STATEMENT_TYPES:
            raise ValueError(f"Unknown statement_type: {row['statement_type']}")
        if row["period_type"] not in PERIOD_TYPES:
            raise ValueError(f"Unknown period_type: {row['period_type']}")
        if row["line_item"] not in CANONICAL_LINE_ITEMS:
            raise ValueError(
                f"line_item '{row['line_item']}' is not in the canonical vocabulary — "
                f"add it to CANONICAL_LINE_ITEMS or fix the source's mapping"
            )

    def _upsert(self, db: Session, row: dict[str, Any], existing_by_key: dict) -> None:
        key = (row["statement_type"], row["period_end"], row["period_type"], row["line_item"])
        existing = existing_by_key.get(key)
        if existing:
            existing.value = row["value"]
            existing.filed_date = row.get("filed_date", existing.filed_date)
        else:
            new_row = FinancialLineItem(
                source=self.source_name,
                symbol=row["symbol"],
                statement_type=row["statement_type"],
                period_end=row["period_end"],
                period_type=row["period_type"],
                line_item=row["line_item"],
                value=row["value"],
                filed_date=row.get("filed_date"),
            )
            db.add(new_row)
            existing_by_key[key] = new_row