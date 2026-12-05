"""
Response cache and request pacing for the outside data providers.

Every Yahoo, Finnhub and Alpha Vantage call goes through cached(): a hit inside
the TTL skips the network; a miss waits for that provider's minimum spacing,
retries with backoff when the provider says "slow down", and if it still
refuses, serves the last cached copy (marked stale in the log) rather than
failing the run.

The cache is a local SQLite file of pickled values. Only this app writes it.
"""

from __future__ import annotations

import logging
import pickle
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

from config.settings import settings

log = logging.getLogger(__name__)

# provider: (minimum seconds between calls, default TTL in seconds)
POLICY = {
    "yahoo": (0.5, 6 * 3600),
    "finnhub": (1.05, 15 * 60),          # free tier: 60 calls/minute
    "alpha_vantage": (12.5, 24 * 3600),  # free tier: 5 calls/minute, 25/day
}
BACKOFF_S = (2, 8, 30)


class RateLimited(RuntimeError):
    """The provider told us to slow down (HTTP 429 or its own wording for it)."""


def looks_rate_limited(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(s in text for s in ("ratelimit", "rate limit", "too many requests", "429", "call frequency"))


class _Pacer:
    def __init__(self):
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def wait(self, provider: str) -> None:
        spacing = POLICY[provider][0]
        with self._lock:
            now = time.monotonic()
            ready_at = self._last.get(provider, 0.0) + spacing
            delay = max(0.0, ready_at - now)
            self._last[provider] = max(now, ready_at)
        if delay:
            time.sleep(delay)


_pacer = _Pacer()
_db_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    path = Path(settings.provider_cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.execute("create table if not exists cache (key text primary key, stored_at real, value blob)")
    return conn


def _read(key: str):
    with _db_lock, _connect() as conn:
        row = conn.execute("select stored_at, value from cache where key = ?", (key,)).fetchone()
    return (row[0], pickle.loads(row[1])) if row else None


def _write(key: str, value) -> None:
    with _db_lock, _connect() as conn:
        conn.execute("insert or replace into cache values (?, ?, ?)",
                     (key, time.time(), pickle.dumps(value, protocol=5)))


def cached(provider: str, key: str, fetch: Callable[[], object], ttl: float | None = None):
    """Return fetch()'s value for `key`, from cache when fresh. Empty results aren't cached."""
    if not settings.provider_cache_enabled:
        return fetch()
    full_key = f"{provider}:{key}"
    ttl = POLICY[provider][1] if ttl is None else ttl
    hit = _read(full_key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    for attempt, backoff in enumerate((*BACKOFF_S, None), start=1):
        _pacer.wait(provider)
        try:
            value = fetch()
        except Exception as exc:
            if not (isinstance(exc, RateLimited) or looks_rate_limited(exc)):
                raise
            if backoff is None:
                if hit:
                    age_h = (time.time() - hit[0]) / 3600
                    log.warning("%s still rate-limited after %d tries; serving cached %s from %.1f h ago",
                                provider, attempt, key, age_h)
                    return hit[1]
                raise RateLimited(f"{provider} is rate-limiting requests and nothing is cached for {key}. "
                                  "Wait a few minutes or use the bundled snapshot.") from exc
            log.info("%s rate-limited (%s); retrying %s in %d s", provider, exc, key, backoff)
            time.sleep(backoff)
            continue
        if value:
            _write(full_key, value)
        return value
