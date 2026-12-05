"""
NewsEngine: orchestrates collection (Finnhub) and LLM-based scoring
(Ollama) of news articles.

Collection and scoring are deliberately separate operations, each
idempotent on its own: collect() can be re-run without duplicating
articles (unique on symbol+url), and score_pending() only touches
articles that haven't been scored yet — a scoring failure on one article
(unparseable LLM response) just leaves it pending for the next run,
never blocks the others.
"""

from datetime import date, datetime, timezone
import logging

from sqlalchemy.orm import Session

from data_collection.sources.news_source import FinnhubNewsCollector
from database.models.news_article import NewsArticle
from llm import LLMUnavailable
from news.sentiment import NewsSentimentClient

logger = logging.getLogger(__name__)


class NewsEngine:
    def __init__(
        self,
        db: Session,
        sentiment_client: NewsSentimentClient | None = None,
        news_collector: FinnhubNewsCollector | None = None,
    ):
        self.db = db
        self.sentiment_client = sentiment_client or NewsSentimentClient()
        self._news_collector = news_collector  # lazily constructed in collect() if not injected

    def collect(self, symbol: str, start: date, end: date) -> int:
        """Fetch and idempotently store articles. Does NOT score them — see score_pending().

        Optimization: existing article URLs for this symbol are loaded once into a set
        before the loop, instead of one dedup-check SELECT per fetched article.
        """
        collector = self._news_collector or FinnhubNewsCollector()
        rows = collector.fetch(symbol, start, end)
        if not rows:
            return 0

        existing_urls = {
            url for (url,) in self.db.query(NewsArticle.url).filter_by(symbol=symbol).all()
        }

        count = 0
        for row in rows:
            if row["url"] not in existing_urls:
                self.db.add(NewsArticle(**row))
                existing_urls.add(row["url"])
                count += 1
            # an existing article's headline/summary/etc. don't change after
            # publication — nothing to update on a re-collect, just skip it
        self.db.commit()
        return count

    def score_pending(self, symbol: str, limit: int = 50) -> int:
        """
        Score every collected-but-unscored article for a symbol. Returns
        the number scored.

        Each article's scoring call is isolated in its own try/except —
        without this, a single transient failure (e.g. the local Ollama
        server crashing mid-batch from memory pressure, a real failure
        mode on lower-RAM machines) would raise out of the whole loop and
        lose all progress already made on the articles scored so far in
        this run. With it, one bad article is just skipped (left pending,
        naturally retryable on the next run) and the rest still complete.
        """
        pending = (
            self.db.query(NewsArticle)
            .filter_by(symbol=symbol, scored_at=None)
            .order_by(NewsArticle.published_at.desc())
            .limit(limit)
            .all()
        )
        scored = 0
        for article in pending:
            try:
                result = self.sentiment_client.score(article.headline, article.summary)
            except LLMUnavailable as e:
                # Provider off or down: every remaining article would fail the same way.
                logger.info("%s: sentiment scoring skipped: %s", symbol, e)
                break
            except Exception as e:  # noqa: BLE001 — one article's failure must not abort the batch
                logger.warning("%s: scoring failed for article %r: %s", symbol, article.headline[:60], e)
                self.db.commit()  # persist everything scored so far before moving on
                continue
            if result is None:
                continue  # LLM response didn't parse — leave unscored, retryable on the next run
            article.sentiment_score = result["sentiment_score"]
            article.sentiment_label = result["sentiment_label"]
            article.is_notable_statement = result["is_notable_statement"]
            article.notable_reason = result["notable_reason"]
            article.scored_at = datetime.now(timezone.utc)
            scored += 1
        self.db.commit()
        return scored

    def collect_and_score(self, symbol: str, start: date, end: date, score_limit: int = 50) -> tuple[int, int]:
        """Convenience wrapper: collect then score in one call. Returns (n_collected, n_scored)."""
        n_collected = self.collect(symbol, start, end)
        n_scored = self.score_pending(symbol, limit=score_limit)
        return n_collected, n_scored