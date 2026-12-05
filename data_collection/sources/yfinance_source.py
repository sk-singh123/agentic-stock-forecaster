"""
Collector for Yahoo Finance data via the `yfinance` library.

No API key required, no hard rate limit for reasonable use — our primary
source for bulk historical OHLCV data.
"""

from datetime import date, timedelta
from typing import Any

import pandas as pd
import yfinance as yf
from tenacity import retry, stop_after_attempt, wait_exponential

from data_collection.provider_cache import cached
from data_collection.sources.base import BaseCollector


class YFinanceCollector(BaseCollector):
    source_name = "yfinance"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def _download(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """Network call, isolated so retry logic doesn't touch transform logic."""
        ticker = yf.Ticker(symbol)
        # yfinance's `end` is exclusive, so add a day to include the requested end date.
        return ticker.history(
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),
            auto_adjust=False,
        )

    def fetch(self, symbol: str, start: date, end: date) -> list[dict[str, Any]]:
        return cached("yahoo", f"history:{symbol}:{start}:{end}",
                      lambda: self._transform(self._download(symbol, start, end), symbol))

    @staticmethod
    def _transform(hist: pd.DataFrame, symbol: str) -> list[dict[str, Any]]:
        """
        Pure function: turns a yfinance-shaped DataFrame into our standard
        row format. No network calls here — this is what unit tests exercise.
        """
        if hist.empty:
            return []

        rows: list[dict[str, Any]] = []
        for idx, r in hist.iterrows():
            row_date = idx.date() if hasattr(idx, "date") else idx
            adj_close = float(r["Adj Close"]) if "Adj Close" in r and pd.notna(r["Adj Close"]) else float(r["Close"])
            rows.append(
                {
                    "symbol": symbol,
                    "date": row_date,
                    "open": float(r["Open"]),
                    "high": float(r["High"]),
                    "low": float(r["Low"]),
                    "close": float(r["Close"]),
                    "adj_close": adj_close,
                    "volume": int(r["Volume"]),
                }
            )
        return rows
