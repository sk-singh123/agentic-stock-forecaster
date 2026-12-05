"""
ORM model for stored price forecasts.

`as_of_date` is the last date of actual data the model saw — the forecast
is only valid conditional on that being "the present" at prediction time,
same point-in-time discipline as every prior phase. Upserted (a forecast
is a computed fact tied to specific inputs, not an audit-log decision like
Phase 8's screening results).
"""

from datetime import date, datetime, timezone

from sqlalchemy import Date, DateTime, Float, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from database.session import Base


class PriceForecast(Base):
    __tablename__ = "price_forecasts"
    __table_args__ = (
        UniqueConstraint(
            "symbol", "model_name", "as_of_date", "target_date", name="uq_price_forecast"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    model_name: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    as_of_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    target_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    horizon_days: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_value: Mapped[float] = mapped_column(Float, nullable=False)
    lower_bound: Mapped[float | None] = mapped_column(Float, nullable=True)
    upper_bound: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    def __repr__(self) -> str:
        return (
            f"<PriceForecast {self.symbol} {self.model_name} "
            f"{self.as_of_date}->{self.target_date}={self.predicted_value:.2f}>"
        )