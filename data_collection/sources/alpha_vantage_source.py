"""
Collector for Alpha Vantage's daily adjusted time series.

Free tier: 25 requests/day, 5/minute (as of writing — verify current limits
at alphavantage.co if requests start failing). Use this as a secondary /
backup source, not the primary bulk loader — yfinance has no such cap.
"""

from datetime import date, datetime
from typing import Any

from alpha_vantage.timeseries import TimeSeries
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings
from data_collection.provider_cache import cached
from data_collection.sources.base import BaseCollector


class AlphaVantageCollector(BaseCollector):
    source_name = "alpha_vantage"

    def __init__(self) -> None:
        if not settings.alpha_vantage_api_key:
            raise ValueError(
                "ALPHA_VANTAGE_API_KEY is not set. Get a free key at "
                "https://www.alphavantage.co/support/#api-key and add it to .env"
            )
        self._ts = TimeSeries(key=settings.alpha_vantage_api_key, output_format="json")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def _download(self, symbol: str) -> dict[str, Any]:
        data, _meta = self._ts.get_daily_adjusted(symbol=symbol, outputsize="full")
        return data

    def fetch(self, symbol: str, start: date, end: date) -> list[dict[str, Any]]:
        # One full-history call per symbol per day; the 25-calls/day free tier makes this matter.
        raw = cached("alpha_vantage", f"daily_adjusted:{symbol}", lambda: self._download(symbol))
        return self._transform(raw, symbol, start, end)

    @staticmethod
    def _transform(
        raw: dict[str, Any], symbol: str, start: date, end: date
    ) -> list[dict[str, Any]]:
        """Pure function: Alpha Vantage's nested JSON -> our standard row format."""
        rows: list[dict[str, Any]] = []
        for date_str, values in raw.items():
            row_date = datetime.strptime(date_str, "%Y-%m-%d").date()
            if not (start <= row_date <= end):
                continue
            rows.append(
                {
                    "symbol": symbol,
                    "date": row_date,
                    "open": float(values["1. open"]),
                    "high": float(values["2. high"]),
                    "low": float(values["3. low"]),
                    "close": float(values["4. close"]),
                    "adj_close": float(values["5. adjusted close"]),
                    "volume": int(values["6. volume"]),
                }
            )
        return sorted(rows, key=lambda r: r["date"])
