"""Provider cache: TTL, pacing, backoff on rate limits, stale copy as last resort."""

import pytest

from config.settings import settings
from data_collection import provider_cache
from data_collection.provider_cache import RateLimited, cached, looks_rate_limited


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(provider_cache, "BACKOFF_S", (0, 0))
    monkeypatch.setitem(provider_cache.POLICY, "yahoo", (0.0, 3600))
    monkeypatch.setitem(provider_cache.POLICY, "finnhub", (0.0, 900))


def counting(value):
    calls = []

    def fetch():
        calls.append(1)
        return value
    return fetch, calls


def test_second_call_inside_ttl_is_served_from_cache():
    fetch, calls = counting([{"date": "2026-12-04", "close": 241.3}])
    assert cached("yahoo", "history:AAPL", fetch) == cached("yahoo", "history:AAPL", fetch)
    assert len(calls) == 1


def test_expired_entry_is_fetched_again():
    fetch, calls = counting(["row"])
    cached("yahoo", "info:TCS.NS", fetch, ttl=0)
    cached("yahoo", "info:TCS.NS", fetch, ttl=0)
    assert len(calls) == 2


def test_empty_results_are_not_cached():
    fetch, calls = counting([])
    cached("finnhub", "company-news:AAPL", fetch)
    cached("finnhub", "company-news:AAPL", fetch)
    assert len(calls) == 2


def test_rate_limit_is_retried_then_succeeds():
    replies = iter([RateLimited("Finnhub returned HTTP 429"), ["article"]])

    def fetch():
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    assert cached("finnhub", "company-news:MSFT", fetch) == ["article"]


def test_persistent_rate_limit_serves_the_stale_copy(monkeypatch):
    cached("yahoo", "history:INFY.NS", lambda: ["old rows"], ttl=3600)

    def throttled():
        raise RuntimeError("YFRateLimitError: Too Many Requests. Rate limited. Try after a while.")

    assert cached("yahoo", "history:INFY.NS", throttled, ttl=0) == ["old rows"]


def test_persistent_rate_limit_with_nothing_cached_names_the_way_out():
    def throttled():
        raise ValueError("Thank you for using Alpha Vantage! Our standard API call frequency is 5 calls per minute")

    with pytest.raises(RateLimited, match="use the bundled snapshot"):
        cached("finnhub", "company-news:NOPE", throttled)


def test_other_errors_are_not_retried_or_hidden():
    calls = []

    def broken():
        calls.append(1)
        raise KeyError("Adj Close")

    with pytest.raises(KeyError):
        cached("yahoo", "history:BAD", broken)
    assert len(calls) == 1


def test_rate_limit_wording_from_each_provider_is_recognised():
    assert looks_rate_limited(RuntimeError("YFRateLimitError: Too Many Requests"))
    assert looks_rate_limited(ValueError("Our standard API call frequency is 5 calls per minute"))
    assert looks_rate_limited(RateLimited("Finnhub returned HTTP 429"))
    assert not looks_rate_limited(KeyError("Adj Close"))


def test_pacer_spaces_calls_to_the_same_provider(monkeypatch):
    monkeypatch.setitem(provider_cache.POLICY, "alpha_vantage", (0.2, 0))
    pacer = provider_cache._Pacer()
    import time
    started = time.perf_counter()
    for _ in range(3):
        pacer.wait("alpha_vantage")
    assert time.perf_counter() - started >= 0.38


def test_cache_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(settings, "provider_cache_enabled", False)
    fetch, calls = counting(["row"])
    cached("yahoo", "history:KO", fetch)
    cached("yahoo", "history:KO", fetch)
    assert len(calls) == 2
