"""
ORM model for screening run results.

Deliberately NOT upserted like PriceBar/FinancialMetric/TechnicalIndicatorValue:
a screening decision is a point-in-time judgment, and re-running screening
tomorrow with fresher data should add a new record, not overwrite today's.
`run_id` groups every symbol evaluated together in one invocation.
"""

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from database.session import Base


class StockScreeningResult(Base):
    __tablename__ = "stock_screening_results"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    symbol: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    screened_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    data_completeness: Mapped[float] = mapped_column(Float, nullable=False)
    reasons: Mapped[str] = mapped_column(Text, nullable=False, default="")

    def __repr__(self) -> str:
        return f"<StockScreeningResult {self.symbol} passed={self.passed} score={self.score} run={self.run_id}>"