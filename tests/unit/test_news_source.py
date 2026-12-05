from datetime import date, datetime, timezone

from data_collection.sources.news_source import FinnhubNewsCollector


def test_transform_produces_standard_rows():
    raw = [
        {
            "headline": "Apple announces new product",
            "summary": "Apple unveiled...",
            "url": "https://example.com/article1",
            "source": "Reuters",
            "datetime": int(datetime(2026, 7, 1, tzinfo=timezone.utc).timestamp()),
        }
    ]
    rows = FinnhubNewsCollector._transform(raw, "AAPL")

    assert len(rows) == 1
    assert rows[0]["symbol"] == "AAPL"
    assert rows[0]["headline"] == "Apple announces new product"
    assert rows[0]["url"] == "https://example.com/article1"
    assert rows[0]["source"] == "Reuters"
    assert rows[0]["published_at"] == date(2026, 7, 1)


def test_transform_skips_articles_missing_headline():
    raw = [{"headline": "", "url": "https://example.com/x", "datetime": 1700000000}]
    assert FinnhubNewsCollector._transform(raw, "AAPL") == []


def test_transform_skips_articles_missing_url():
    raw = [{"headline": "Some headline", "url": "", "datetime": 1700000000}]
    assert FinnhubNewsCollector._transform(raw, "AAPL") == []


def test_transform_skips_articles_missing_datetime():
    raw = [{"headline": "Some headline", "url": "https://example.com/x", "datetime": None}]
    assert FinnhubNewsCollector._transform(raw, "AAPL") == []


def test_transform_handles_empty_response():
    assert FinnhubNewsCollector._transform([], "AAPL") == []


def test_transform_defaults_missing_summary_and_source_to_empty_string():
    raw = [{"headline": "Headline only", "url": "https://example.com/x", "datetime": 1700000000}]
    rows = FinnhubNewsCollector._transform(raw, "AAPL")
    assert rows[0]["summary"] == ""
    assert rows[0]["source"] == ""


def test_transform_strips_whitespace_from_text_fields():
    raw = [{"headline": "  Padded headline  ", "url": " https://example.com/x ", "datetime": 1700000000}]
    rows = FinnhubNewsCollector._transform(raw, "AAPL")
    assert rows[0]["headline"] == "Padded headline"
    assert rows[0]["url"] == "https://example.com/x"