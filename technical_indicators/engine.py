"""
IndicatorEngine: loads stored price bars for a symbol, computes every
technical indicator, and persists results — same idempotent upsert
pattern used throughout this project.
"""

import pandas as pd
from sqlalchemy.orm import Session

from database.models.technical_indicator import TechnicalIndicatorValue
from database.queries import get_price_frame
from technical_indicators import formulas


class IndicatorEngine:
    def __init__(self, db: Session):
        self.db = db

    def _load_price_frame(self, symbol: str) -> pd.DataFrame:
        """Reconciled high/low/close price frame for one symbol, sorted by date."""
        return get_price_frame(self.db, symbol)

    def compute_for_symbol(self, symbol: str) -> pd.DataFrame:
        price_df = self._load_price_frame(symbol)
        if price_df.empty:
            return pd.DataFrame()
        return formulas.compute_all_indicators(price_df)

    def compute_and_store(self, symbol: str) -> int:
        indicators_df = self.compute_for_symbol(symbol)
        if indicators_df.empty:
            return 0

        count = 0
        for d, row in indicators_df.iterrows():
            for indicator_name, value in row.items():
                if pd.isna(value):
                    continue  # warm-up period — genuinely not computable yet, don't store
                self._upsert(symbol, d, indicator_name, float(value))
                count += 1
        self.db.commit()
        return count

    def _upsert(self, symbol: str, date_, indicator_name: str, value: float) -> None:
        if indicator_name not in formulas.INDICATOR_NAMES:
            raise ValueError(f"'{indicator_name}' is not a recognized indicator")

        existing = (
            self.db.query(TechnicalIndicatorValue)
            .filter_by(symbol=symbol, date=date_, indicator_name=indicator_name)
            .one_or_none()
        )
        if existing:
            existing.value = value
        else:
            self.db.add(
                TechnicalIndicatorValue(
                    symbol=symbol, date=date_, indicator_name=indicator_name, value=value
                )
            )