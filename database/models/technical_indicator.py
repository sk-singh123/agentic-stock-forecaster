"""ORM model for computed technical indicator values (Phase 7 output)."""

from datetime import date, datetime, timezone

from sqlalchemy import Date, DateTime, Float, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from database.session import Base


class TechnicalIndicatorValue(Base):
    __tablename__ = "technical_indicator_values"
    __table_args__ = (
        UniqueConstraint("symbol", "date", "indicator_name", name="uq_technical_indicator_value"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    indicator_name: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    def __repr__(self) -> str:
        return f"<TechnicalIndicatorValue {self.symbol} {self.indicator_name}={self.value} @{self.date}>"