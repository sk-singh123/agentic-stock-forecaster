"""ORM model for computed risk metrics (Phase 12 output)."""

from datetime import date, datetime, timezone

from sqlalchemy import Date, DateTime, Float, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from database.session import Base


class RiskMetric(Base):
    __tablename__ = "risk_metrics"
    __table_args__ = (
        UniqueConstraint(
            "symbol", "as_of_date", "window_days", "metric_name", name="uq_risk_metric"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    as_of_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    window_days: Mapped[int] = mapped_column(Integer, nullable=False)
    metric_name: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    def __repr__(self) -> str:
        return f"<RiskMetric {self.symbol} {self.metric_name}={self.value:.4f} @{self.as_of_date}>"