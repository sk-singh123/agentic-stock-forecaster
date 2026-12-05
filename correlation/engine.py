"""
CorrelationEngine: builds a returns matrix across a symbol universe,
computes trailing-window pairwise correlation, and stores results with
canonical pair ordering and a minimum-overlap statistical guard.
"""

import pandas as pd
from sqlalchemy.orm import Session

from correlation.returns import compute_log_returns
from database.models.correlation import StockCorrelation
from database.queries import get_price_series


class CorrelationEngine:
    def __init__(self, db: Session, window_days: int = 90, min_overlap: int = 30):
        self.db = db
        self.window_days = window_days
        self.min_overlap = min_overlap

    def _load_price_series(self, symbol: str) -> pd.Series:
        """Adjusted-close price series for one symbol, source-reconciled, sorted by date."""
        return get_price_series(self.db, symbol)

    def build_returns_matrix(self, symbols: list[str]) -> pd.DataFrame:
        """
        Log returns for every symbol, aligned on the union of trading dates
        (pandas fills gaps with NaN), then sliced to the trailing `window_days` rows.
        """
        series_dict = {}
        for symbol in symbols:
            prices = self._load_price_series(symbol)
            if prices.empty:
                continue
            series_dict[symbol] = compute_log_returns(prices)

        if not series_dict:
            return pd.DataFrame()

        df = pd.DataFrame(series_dict).sort_index()
        return df.tail(self.window_days)

    def compute_correlation_matrix(self, returns_df: pd.DataFrame) -> pd.DataFrame:
        """pandas' min_periods gives us the statistical-significance guard for free (NaN if too few overlapping points)."""
        return returns_df.corr(min_periods=self.min_overlap)

    def compute_and_store(self, symbols: list[str]) -> int:
        returns_df = self.build_returns_matrix(symbols)
        if returns_df.empty or returns_df.shape[1] < 2:
            return 0

        corr_matrix = self.compute_correlation_matrix(returns_df)
        period_end = returns_df.index.max()

        # Batch-load existing rows for this window once instead of one SELECT per pair
        # — for n symbols there are n*(n-1)/2 pairs (190 for a 20-symbol universe), so
        # this turns up to ~190 round trips into 1.
        existing_rows = self.db.query(StockCorrelation).filter_by(window_days=self.window_days).all()
        existing_by_key = {(r.symbol_a, r.symbol_b, r.period_end): r for r in existing_rows}

        count = 0
        cols = list(corr_matrix.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                s1, s2 = cols[i], cols[j]
                corr_value = corr_matrix.loc[s1, s2]
                if pd.isna(corr_value):
                    continue  # below min_overlap — not statistically meaningful, skip

                overlap = returns_df[[s1, s2]].dropna().shape[0]
                symbol_a, symbol_b = sorted([s1, s2])
                self._upsert(symbol_a, symbol_b, period_end, float(corr_value), overlap, existing_by_key)
                count += 1

        self.db.commit()
        return count

    def _upsert(
        self, symbol_a: str, symbol_b: str, period_end, correlation: float, observation_count: int,
        existing_by_key: dict,
    ) -> None:
        key = (symbol_a, symbol_b, period_end)
        existing = existing_by_key.get(key)
        if existing:
            existing.correlation = correlation
            existing.observation_count = observation_count
        else:
            new_row = StockCorrelation(
                symbol_a=symbol_a,
                symbol_b=symbol_b,
                period_end=period_end,
                window_days=self.window_days,
                correlation=correlation,
                observation_count=observation_count,
            )
            self.db.add(new_row)
            existing_by_key[key] = new_row

    def get_correlated_pairs(self, threshold: float = 0.7, period_end=None) -> list[tuple[str, str, float]]:
        """Convenience query for Phase 10's graph builder: pairs at or above a correlation threshold."""
        query = self.db.query(StockCorrelation).filter(
            StockCorrelation.window_days == self.window_days,
            StockCorrelation.correlation >= threshold,
        )
        if period_end is not None:
            query = query.filter(StockCorrelation.period_end == period_end)
        return [(r.symbol_a, r.symbol_b, r.correlation) for r in query.all()]