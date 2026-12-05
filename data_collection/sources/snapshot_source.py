"""Price collector and metric seeding backed by the bundled snapshot, for offline agent runs."""

from datetime import date
from typing import Any

from sqlalchemy.orm import Session

from analysis import snapshot
from data_collection.sources.base import BaseCollector
from database.models.financial_metric import FinancialMetric

# snapshot .info key -> screening metric name, with the unit change the screener expects.
# yfinance reports debtToEquity in percent (135.2 means 1.352x).
SCREENING_METRICS = {
    "profitMargins": ("net_margin", 1.0),
    "returnOnEquity": ("roe", 1.0),
    "debtToEquity": ("debt_to_equity", 0.01),
    "currentRatio": ("current_ratio", 1.0),
    "freeCashflow": ("free_cash_flow", 1.0),
}


class SnapshotCollector(BaseCollector):
    source_name = "snapshot"

    def fetch(self, symbol: str, start: date, end: date) -> list[dict[str, Any]]:
        frame = snapshot.price_frame(symbol, start, end)
        return [{"symbol": symbol, "date": d.date(), "open": float(r.open), "high": float(r.high),
                 "low": float(r.low), "close": float(r.close), "adj_close": float(r.adj_close),
                 "volume": int(r.volume)} for d, r in frame.iterrows()]


def seed_metrics_from_snapshot(db: Session, symbol: str) -> int:
    """Store the snapshot's current ratios as screening metrics. Not point-in-time data."""
    try:
        info = snapshot.company_info(symbol)
    except KeyError:
        return 0
    as_of = snapshot.end_date().date()
    existing = {m.metric_name: m for m in db.query(FinancialMetric).filter_by(
        symbol=symbol, period_end=as_of, period_type="snapshot").all()}
    stored = 0
    for key, (name, scale) in SCREENING_METRICS.items():
        value = info.get(key)
        if not isinstance(value, (int, float)):
            continue
        if name in existing:
            existing[name].value = float(value) * scale
        else:
            db.add(FinancialMetric(symbol=symbol, period_end=as_of, period_type="snapshot",
                                   metric_name=name, value=float(value) * scale))
        stored += 1
    db.commit()
    return stored
