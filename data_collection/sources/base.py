"""
Common interface every market-data source implements.

Design: subclasses implement only `fetch()` (network I/O + normalization
to a standard row shape). `collect_and_store()` is shared here so storage
logic — including upsert semantics — lives in exactly one place and every
new data source gets it for free.

The upsert is implemented as a portable "check, then insert-or-update" via
the ORM (works identically on SQLite in tests and PostgreSQL in production).
Existence checks are batched into one SELECT per collect_and_store() call
rather than one per row (see collect_and_store/_upsert below). For very
large bulk loads you could go further and use a single PostgreSQL
`INSERT ... ON CONFLICT DO UPDATE` statement — noted here as a possible
future optimization, but it would need a SQLite-compatible fallback since
the unit suite runs on SQLite.
"""

from abc import ABC, abstractmethod
from datetime import date
from typing import Any

from sqlalchemy.orm import Session

from database.models.price import PriceBar

REQUIRED_ROW_KEYS = {"symbol", "date", "open", "high", "low", "close", "adj_close", "volume"}


class BaseCollector(ABC):
    #: Set by each subclass; stored on every row so we know where data came from.
    source_name: str

    @abstractmethod
    def fetch(self, symbol: str, start: date, end: date) -> list[dict[str, Any]]:
        """
        Return one dict per trading day with keys:
        symbol, date, open, high, low, close, adj_close, volume
        """
        raise NotImplementedError

    def collect_and_store(self, symbol: str, start: date, end: date, db: Session) -> int:
        """Fetch rows for `symbol` and upsert them. Returns the number of rows processed.

        Optimization: existing PriceBar rows for this (symbol, source) are loaded once
        into memory before the loop, instead of one existence-check SELECT per row. A
        multi-year fetch is easily 250+ rows/year — this turns that many round trips
        into 1.
        """
        rows = self.fetch(symbol, start, end)
        if not rows:
            return 0

        for row in rows:
            missing = REQUIRED_ROW_KEYS - row.keys()
            if missing:
                raise ValueError(f"Row missing required keys {missing}: {row}")

        existing_rows = db.query(PriceBar).filter_by(symbol=symbol, source=self.source_name).all()
        existing_by_date = {r.date: r for r in existing_rows}

        for row in rows:
            self._upsert(db, row, existing_by_date)
        db.commit()
        return len(rows)

    def _upsert(self, db: Session, row: dict[str, Any], existing_by_date: dict) -> None:
        existing = existing_by_date.get(row["date"])
        if existing:
            for key in ("open", "high", "low", "close", "adj_close", "volume"):
                setattr(existing, key, row[key])
        else:
            new_row = PriceBar(source=self.source_name, **row)
            db.add(new_row)
            existing_by_date[row["date"]] = new_row