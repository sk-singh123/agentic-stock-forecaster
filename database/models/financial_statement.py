"""
ORM model for financial statement line items, stored EAV-style
(Entity-Attribute-Value): one row per (symbol, statement, period, line item).

Why EAV instead of columns-per-metric: yfinance and SEC EDGAR report
different sets of line items with different names, and companies
themselves report different things. Hardcoding columns means every new
line item is a migration; EAV means it's just a new row with a new
`line_item` value. The tradeoff is queries need a WHERE on `line_item`
instead of just SELECTing a column — worth it here for flexibility.
"""

from datetime import date, datetime, timezone

from sqlalchemy import Date, DateTime, Float, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from database.session import Base

# Canonical vocabulary every source's `_transform()` must map onto.
# Phase 6's metrics engine queries these names, never source-specific labels.
CANONICAL_LINE_ITEMS = {
    "total_revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "total_assets",
    "total_liabilities",
    "total_equity",
    "current_assets",
    "current_liabilities",
    "cash_and_equivalents",
    "total_debt",
    "operating_cash_flow",
    "capital_expenditures",
    "shares_outstanding",
}

STATEMENT_TYPES = {"income_statement", "balance_sheet", "cash_flow"}
PERIOD_TYPES = {"annual", "quarterly"}


class FinancialLineItem(Base):
    __tablename__ = "financial_line_items"
    __table_args__ = (
        UniqueConstraint(
            "symbol",
            "statement_type",
            "period_end",
            "period_type",
            "line_item",
            "source",
            name="uq_financial_line_item",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    statement_type: Mapped[str] = mapped_column(String(32), nullable=False)
    period_end: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    period_type: Mapped[str] = mapped_column(String(16), nullable=False)
    line_item: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    currency: Mapped[str] = mapped_column(String(8), default="USD")

    source: Mapped[str] = mapped_column(String(32), nullable=False)
    filed_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    def __repr__(self) -> str:
        return (
            f"<FinancialLineItem {self.symbol} {self.statement_type}/{self.line_item} "
            f"{self.period_end}={self.value} source={self.source}>"
        )
