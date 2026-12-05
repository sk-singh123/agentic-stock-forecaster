"""
Tests FinnhubQuoteClient WITHOUT hitting Finnhub's real API — same
philosophy as every other collector test in this project: the network
call (_fetch) is monkeypatched, so get_quote's actual validation logic
(the empty-quote check) is what's under test, and runs instantly rather
than waiting through tenacity's real retry backoff.
"""

import pytest

from config.settings import settings
from data_collection.sources.finnhub_source import FinnhubQuoteClient


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(settings, "finnhub_api_key", "fake-key-for-testing")
    return FinnhubQuoteClient()


def test_get_quote_returns_valid_payload(client, monkeypatch):
    canned = {"c": 202.5, "h": 205.0, "l": 199.0, "o": 200.0, "pc": 198.0, "t": 1234567890}
    monkeypatch.setattr(client, "_fetch", lambda symbol: canned)

    result = client.get_quote("AAPL")
    assert result == canned


def test_get_quote_raises_for_zero_current_price_without_retry_delay(client, monkeypatch):
    """Regression test for the retry/validation split: this must raise
    immediately (ValueError), NOT after tenacity's multi-second retry
    backoff — proving _fetch and get_quote's validation are properly
    separated, not both wrapped in @retry."""
    monkeypatch.setattr(client, "_fetch", lambda symbol: {"c": 0})

    with pytest.raises(ValueError, match="No quote data returned"):
        client.get_quote("DELISTED")


def test_get_quote_raises_for_missing_current_price(client, monkeypatch):
    monkeypatch.setattr(client, "_fetch", lambda symbol: {"h": 10.0})  # no "c" key at all

    with pytest.raises(ValueError, match="No quote data returned"):
        client.get_quote("BADTICKER")


def test_constructor_raises_without_api_key(monkeypatch):
    monkeypatch.setattr(settings, "finnhub_api_key", "")
    with pytest.raises(ValueError, match="FINNHUB_API_KEY is not set"):
        FinnhubQuoteClient()