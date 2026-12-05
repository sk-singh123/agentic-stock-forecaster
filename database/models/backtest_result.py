"""
ORM model for backtest accuracy results — a diagnostic about how good a
model's predictions have historically been, kept separate from
PriceForecast (an actual future prediction). Upserted per (symbol,
model_name, as_of_date, horizon_days).
"""

from datetime import date, datetime, timezone

from sqlalchemy import Date, DateTime, Float, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from database.session import Base


class ForecastBacktestResult(Base):
    __tablename__ = "forecast_backtest_results"
    __table_args__ = (
        UniqueConstraint(
            "symbol", "model_name", "as_of_date", "horizon_days", name="uq_forecast_backtest_result"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    model_name: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    as_of_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    horizon_days: Mapped[int] = mapped_column(Integer, nullable=False)
    mae: Mapped[float] = mapped_column(Float, nullable=False)
    rmse: Mapped[float] = mapped_column(Float, nullable=False)
    mape: Mapped[float | None] = mapped_column(Float, nullable=True)
    n_test_points: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    def __repr__(self) -> str:
        return f"<ForecastBacktestResult {self.symbol} {self.model_name} mae={self.mae:.3f} @{self.as_of_date}>"