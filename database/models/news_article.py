"""
ORM model for collected news articles, with LLM-derived sentiment and
"notable statement" flagging attached once scored.

Two-phase lifecycle, reflected in nullable fields: a row is inserted at
COLLECTION time with just the raw article data (sentiment_score etc. all
NULL), then updated at SCORING time once the local LLM has processed it.
This split matters because collection (Finnhub) and scoring (Ollama) are
two independent operations that can fail/retry independently — an article
we successfully collected but haven't scored yet is still useful data,
not an error state.
"""

from datetime import date, datetime, timezone

from sqlalchemy import Date, DateTime, Float, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from database.session import Base


class NewsArticle(Base):
    __tablename__ = "news_articles"
    __table_args__ = (
        # Same (symbol, url) can't be collected twice — Finnhub sometimes
        # returns the same article across overlapping date-range requests.
        UniqueConstraint("symbol", "url", name="uq_news_article_symbol_url"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    headline: Mapped[str] = mapped_column(Text, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    url: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    published_at: Mapped[date] = mapped_column(Date, index=True, nullable=False)

    # Populated by the scoring phase (news/sentiment.py); NULL until scored.
    sentiment_score: Mapped[float | None] = mapped_column(Float, nullable=True)  # -1.0 to 1.0
    sentiment_label: Mapped[str | None] = mapped_column(String(16), nullable=True)  # "positive"/"neutral"/"negative"
    is_notable_statement: Mapped[bool | None] = mapped_column(nullable=True)
    notable_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    scored_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return f"<NewsArticle {self.symbol} {self.published_at} '{self.headline[:40]}...'>"