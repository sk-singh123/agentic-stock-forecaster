"""ORM model for computed portfolio allocations (Phase 19 output)."""

from datetime import date, datetime, timezone

from sqlalchemy import Date, DateTime, Float, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from database.session import Base


class PortfolioAllocation(Base):
    __tablename__ = "portfolio_allocations"
    __table_args__ = (
        UniqueConstraint("method", "as_of_date", "symbol", name="uq_portfolio_allocation"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    method: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    as_of_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    symbol: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    weight: Mapped[float] = mapped_column(Float, nullable=False)
    # Annualized expected return used AS INPUT to this allocation (from the
    # forecast model specified at construction time) — stored alongside the
    # weight so a stored allocation is self-explanatory later without
    # needing to re-derive what return assumption produced it.
    expected_return: Mapped[float] = mapped_column(Float, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    def __repr__(self) -> str:
        return f"<PortfolioAllocation {self.method} {self.symbol}={self.weight:.4f} @{self.as_of_date}>"