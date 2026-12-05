"""
Finnhub real-time quote client.

Deliberately NOT a BaseCollector subclass: Finnhub's free tier gives you
a live quote (current price, day high/low/open, previous close) rather
than historical daily candles for stocks, so its data shape doesn't match
our OHLCV-per-day model.
"""

from typing import Any

import finnhub
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings


class FinnhubQuoteClient:
    def __init__(self) -> None:
        if not settings.finnhub_api_key:
            raise ValueError(
                "FINNHUB_API_KEY is not set. Get a free key at "
                "https://finnhub.io/register and add it to .env"
            )
        self._client = finnhub.Client(api_key=settings.finnhub_api_key)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def _fetch(self, symbol: str) -> dict[str, Any]:
        """
        Network call, isolated so retries cover only genuine transient
        failures (timeouts, rate limits) — NOT the "no data for this
        symbol" business-logic check below, which retrying can't fix and
        would only slow down a test suite or a caller for no benefit.
        """
        return self._client.quote(symbol)

    def get_quote(self, symbol: str) -> dict[str, Any]:
        """
        Returns Finnhub's raw quote payload:
        {c: current, h: high, l: low, o: open, pc: previous close, t: timestamp}
        """
        quote = self._fetch(symbol)
        if quote.get("c") is None or quote.get("c") == 0:
            raise ValueError(f"No quote data returned for symbol '{symbol}'")
        return quote