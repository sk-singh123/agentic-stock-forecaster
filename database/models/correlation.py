"""
ORM model for pairwise stock return correlations.

Canonicalized so correlation is stored exactly once per pair per
(period_end, window_days): symbol_a is always the alphabetically-first
symbol. Upserted like FinancialMetric/TechnicalIndicatorValue — a
correlation is a computed statistic, not a point-in-time decision log
like Phase 8's screening results.
"""

from datetime import date, datetime, timezone

from sqlalchemy import Date, DateTime, Float, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from database.session import Base


class StockCorrelation(Base):
    __tablename__ = "stock_correlations"
    __table_args__ = (
        UniqueConstraint(
            "symbol_a", "symbol_b", "period_end", "window_days", name="uq_stock_correlation"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    symbol_a: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    symbol_b: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    period_end: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    window_days: Mapped[int] = mapped_column(Integer, nullable=False)
    correlation: Mapped[float] = mapped_column(Float, nullable=False)
    observation_count: Mapped[int] = mapped_column(Integer, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    def __repr__(self) -> str:
        return (
            f"<StockCorrelation {self.symbol_a}-{self.symbol_b} "
            f"corr={self.correlation:.3f} window={self.window_days}d @{self.period_end}>"
        )