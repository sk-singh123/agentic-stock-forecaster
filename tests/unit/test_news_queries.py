from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.news_article import NewsArticle
from database.queries import get_aggregate_sentiment, get_recent_news
from database.session import Base


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def _scored_article(symbol="AAPL", days_ago=1, score=0.5, label="positive", notable=False, reason="", headline="Headline"):
    return NewsArticle(
        symbol=symbol, headline=headline, summary="Summary", url=f"https://example.com/{headline}",
        source="Reuters", published_at=date.today() - timedelta(days=days_ago),
        sentiment_score=score, sentiment_label=label, is_notable_statement=notable,
        notable_reason=reason, scored_at=datetime.now(timezone.utc),
    )


def _unscored_article(symbol="AAPL", days_ago=1, headline="Unscored"):
    return NewsArticle(
        symbol=symbol, headline=headline, summary="Summary", url=f"https://example.com/{headline}",
        source="Reuters", published_at=date.today() - timedelta(days=days_ago),
        sentiment_score=None, sentiment_label=None, is_notable_statement=None, scored_at=None,
    )


def test_get_recent_news_excludes_unscored_by_default(db_session):
    db_session.add(_scored_article(headline="Scored"))
    db_session.add(_unscored_article(headline="Unscored"))
    db_session.commit()

    results = get_recent_news(db_session, "AAPL")
    assert len(results) == 1
    assert results[0].headline == "Scored"


def test_get_recent_news_includes_unscored_when_requested(db_session):
    db_session.add(_scored_article(headline="Scored"))
    db_session.add(_unscored_article(headline="Unscored"))
    db_session.commit()

    results = get_recent_news(db_session, "AAPL", scored_only=False)
    assert len(results) == 2


def test_get_recent_news_excludes_articles_outside_the_window(db_session):
    db_session.add(_scored_article(headline="Recent", days_ago=2))
    db_session.add(_scored_article(headline="Old", days_ago=30))
    db_session.commit()

    results = get_recent_news(db_session, "AAPL", days=7)
    headlines = {a.headline for a in results}
    assert headlines == {"Recent"}


def test_get_aggregate_sentiment_computes_mean(db_session):
    db_session.add(_scored_article(headline="A", score=0.6))
    db_session.add(_scored_article(headline="B", score=0.2))
    db_session.commit()

    result = get_aggregate_sentiment(db_session, "AAPL")
    assert result["mean_sentiment"] == pytest.approx(0.4)
    assert result["n_articles"] == 2


def test_get_aggregate_sentiment_collects_notable_statements(db_session):
    db_session.add(_scored_article(headline="Regular news", notable=False))
    db_session.add(_scored_article(headline="CEO announcement", notable=True, reason="New CEO appointed"))
    db_session.commit()

    result = get_aggregate_sentiment(db_session, "AAPL")
    assert len(result["notable_statements"]) == 1
    assert result["notable_statements"][0]["headline"] == "CEO announcement"
    assert result["notable_statements"][0]["reason"] == "New CEO appointed"


def test_get_aggregate_sentiment_none_when_no_scored_articles(db_session):
    db_session.add(_unscored_article())
    db_session.commit()
    assert get_aggregate_sentiment(db_session, "AAPL") is None


def test_get_aggregate_sentiment_none_for_unknown_symbol(db_session):
    assert get_aggregate_sentiment(db_session, "GHOST") is None