"""
Collector for company news via Finnhub's free /company-news endpoint.

Finnhub chosen over Alpha Vantage's NEWS_SENTIMENT endpoint deliberately:
Alpha Vantage's free tier caps at 25 requests/day total (already a known
constraint from Phase 5's financial statement collection) — far too tight
for regularly polling news across a symbol universe. Finnhub's free tier
is far more generous for this volume. The tradeoff: Finnhub doesn't
pre-compute sentiment for you, which is why news/sentiment.py exists —
we score it ourselves with the local LLM instead.
"""

from datetime import date, datetime
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings


class FinnhubNewsCollector:
    source_name = "finnhub"

    def __init__(self) -> None:
        if not settings.finnhub_api_key:
            raise ValueError(
                "FINNHUB_API_KEY is not set. Get a free key at "
                "https://finnhub.io/register and add it to .env"
            )
        import finnhub

        self._client = finnhub.Client(api_key=settings.finnhub_api_key)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def _fetch(self, symbol: str, start: date, end: date) -> list[dict[str, Any]]:
        """Network call, isolated so retries don't touch transform logic."""
        return self._client.company_news(symbol, _from=start.isoformat(), to=end.isoformat())

    def fetch(self, symbol: str, start: date, end: date) -> list[dict[str, Any]]:
        raw = self._fetch(symbol, start, end)
        return self._transform(raw, symbol)

    @staticmethod
    def _transform(raw: list[dict[str, Any]], symbol: str) -> list[dict[str, Any]]:
        """
        Pure function: Finnhub's article-shaped dicts -> our standard row
        format. No network calls here — this is what unit tests exercise.
        """
        rows: list[dict[str, Any]] = []
        for item in raw:
            headline = (item.get("headline") or "").strip()
            url = (item.get("url") or "").strip()
            if not headline or not url:
                continue  # a malformed entry with no headline/url isn't a usable article

            unix_ts = item.get("datetime")
            if not unix_ts:
                continue
            published_at = datetime.fromtimestamp(unix_ts, tz=None).date()

            rows.append(
                {
                    "symbol": symbol,
                    "headline": headline,
                    "summary": (item.get("summary") or "").strip(),
                    "url": url,
                    "source": (item.get("source") or "").strip(),
                    "published_at": published_at,
                }
            )
        return rows