from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.news_article import NewsArticle
from database.session import Base
from news.engine import NewsEngine


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


class FakeNewsCollector:
    def __init__(self, canned_rows):
        self._canned_rows = canned_rows

    def fetch(self, symbol, start, end):
        return self._canned_rows


class FakeSentimentClient:
    """Scores every article as a fixed canned result, or returns None for
    articles whose headline is in `unparseable_headlines` (simulating an
    LLM response that failed to parse)."""

    def __init__(self, canned_result=None, unparseable_headlines=frozenset()):
        self.canned_result = canned_result or {
            "sentiment_score": 0.5, "sentiment_label": "positive",
            "is_notable_statement": False, "notable_reason": "",
        }
        self.unparseable_headlines = unparseable_headlines
        self.score_calls = []

    def score(self, headline, summary):
        self.score_calls.append(headline)
        if headline in self.unparseable_headlines:
            return None
        return self.canned_result


def _article_row(headline="Some headline", url="https://example.com/1", symbol="AAPL"):
    return {
        "symbol": symbol, "headline": headline, "summary": "A summary.",
        "url": url, "source": "Reuters", "published_at": date(2026, 7, 1),
    }


# --- collect() ---


def test_collect_stores_new_articles(db_session):
    collector = FakeNewsCollector([_article_row()])
    engine = NewsEngine(db_session, news_collector=collector)

    n = engine.collect("AAPL", date(2026, 7, 1), date(2026, 7, 5))

    assert n == 1
    assert db_session.query(NewsArticle).count() == 1


def test_collect_is_idempotent_on_symbol_and_url(db_session):
    collector = FakeNewsCollector([_article_row()])
    engine = NewsEngine(db_session, news_collector=collector)

    engine.collect("AAPL", date(2026, 7, 1), date(2026, 7, 5))
    n2 = engine.collect("AAPL", date(2026, 7, 1), date(2026, 7, 5))

    assert n2 == 0  # same article already stored, not duplicated
    assert db_session.query(NewsArticle).count() == 1


def test_collect_stores_multiple_distinct_articles(db_session):
    rows = [_article_row(headline="Article 1", url="https://example.com/1"),
            _article_row(headline="Article 2", url="https://example.com/2")]
    engine = NewsEngine(db_session, news_collector=FakeNewsCollector(rows))

    n = engine.collect("AAPL", date(2026, 7, 1), date(2026, 7, 5))
    assert n == 2


# --- score_pending() ---


def test_score_pending_scores_unscored_articles(db_session):
    engine = NewsEngine(db_session, news_collector=FakeNewsCollector([_article_row()]))
    engine.collect("AAPL", date(2026, 7, 1), date(2026, 7, 5))

    fake_client = FakeSentimentClient()
    engine.sentiment_client = fake_client
    n_scored = engine.score_pending("AAPL")

    assert n_scored == 1
    article = db_session.query(NewsArticle).one()
    assert article.sentiment_score == 0.5
    assert article.sentiment_label == "positive"
    assert article.scored_at is not None


def test_score_pending_skips_already_scored_articles(db_session):
    engine = NewsEngine(db_session, news_collector=FakeNewsCollector([_article_row()]))
    engine.collect("AAPL", date(2026, 7, 1), date(2026, 7, 5))

    fake_client = FakeSentimentClient()
    engine.sentiment_client = fake_client
    engine.score_pending("AAPL")
    engine.score_pending("AAPL")  # second call — nothing left to score

    assert len(fake_client.score_calls) == 1  # only scored once, not re-scored


def test_score_pending_leaves_unparseable_articles_unscored_for_retry(db_session):
    rows = [_article_row(headline="Bad response headline", url="https://example.com/1")]
    engine = NewsEngine(db_session, news_collector=FakeNewsCollector(rows))
    engine.collect("AAPL", date(2026, 7, 1), date(2026, 7, 5))

    engine.sentiment_client = FakeSentimentClient(unparseable_headlines={"Bad response headline"})
    n_scored = engine.score_pending("AAPL")

    assert n_scored == 0
    article = db_session.query(NewsArticle).one()
    assert article.scored_at is None  # left pending, not marked as failed permanently


def test_score_pending_one_bad_article_does_not_block_others(db_session):
    rows = [
        _article_row(headline="Good headline", url="https://example.com/1"),
        _article_row(headline="Bad headline", url="https://example.com/2"),
    ]
    engine = NewsEngine(db_session, news_collector=FakeNewsCollector(rows))
    engine.collect("AAPL", date(2026, 7, 1), date(2026, 7, 5))

    engine.sentiment_client = FakeSentimentClient(unparseable_headlines={"Bad headline"})
    n_scored = engine.score_pending("AAPL")

    assert n_scored == 1
    good = db_session.query(NewsArticle).filter_by(headline="Good headline").one()
    bad = db_session.query(NewsArticle).filter_by(headline="Bad headline").one()
    assert good.scored_at is not None
    assert bad.scored_at is None


# --- collect_and_score() ---


def test_collect_and_score_runs_both_phases(db_session):
    engine = NewsEngine(
        db_session,
        news_collector=FakeNewsCollector([_article_row()]),
        sentiment_client=FakeSentimentClient(),
    )
    n_collected, n_scored = engine.collect_and_score("AAPL", date(2026, 7, 1), date(2026, 7, 5))
    assert n_collected == 1
    assert n_scored == 1


def test_score_pending_isolates_a_hard_failure_and_keeps_scoring_the_rest(db_session):
    """Not just an unparseable response (None) - a genuine EXCEPTION from one
    article's scoring call (e.g. Ollama crashing mid-batch) must not lose
    progress on the articles before/after it in the same run."""
    rows = [
        _article_row(headline="Article 1", url="https://example.com/1"),
        _article_row(headline="Article 2 (crashes)", url="https://example.com/2"),
        _article_row(headline="Article 3", url="https://example.com/3"),
    ]
    engine = NewsEngine(db_session, news_collector=FakeNewsCollector(rows))
    engine.collect("AAPL", date(2026, 7, 1), date(2026, 7, 5))

    class CrashingSentimentClient:
        def __init__(self):
            self.calls = []

        def score(self, headline, summary):
            self.calls.append(headline)
            if "crashes" in headline:
                raise ConnectionError("simulated Ollama crash mid-batch")
            return {"sentiment_score": 0.5, "sentiment_label": "positive", "is_notable_statement": False, "notable_reason": ""}

    engine.sentiment_client = CrashingSentimentClient()
    n_scored = engine.score_pending("AAPL")

    assert n_scored == 2  # articles 1 and 3 succeeded despite article 2 crashing
    assert len(engine.sentiment_client.calls) == 3  # all three were attempted, not stopped early

    crashed = db_session.query(NewsArticle).filter_by(headline="Article 2 (crashes)").one()
    assert crashed.scored_at is None  # left pending, not lost or marked as permanently failed

    good1 = db_session.query(NewsArticle).filter_by(headline="Article 1").one()
    good3 = db_session.query(NewsArticle).filter_by(headline="Article 3").one()
    assert good1.scored_at is not None
    assert good3.scored_at is not None