# Testing Strategy

This project uses two tiers of tests.

## Unit tests (`tests/unit/`) — run constantly

- Every engine (collectors, metrics, indicators, screening, correlation,
  graph, forecasting, risk, RAG, agent graph, dashboard data access) is
  tested against an **in-memory SQLite database**, never a live Postgres.
- Network-dependent calls (yfinance, SEC EDGAR, Ollama, Qdrant) are never
  made in unit tests — either the pure transformation logic is tested with
  fabricated API-shaped data, or a fake/dependency-injected stand-in
  proves the orchestration logic without touching the network.
- About a minute for the whole suite on a 2-vCPU machine (see RESULTS.md for the current count and time).

Run with:
```bash
pytest
```
(`pytest.ini`'s `addopts` excludes integration tests by default — no flag needed.)

## Integration tests (`tests/integration/`) — run before a release, or when debugging cross-service issues

- Hit **real** Postgres, Qdrant, Ollama, and the real yfinance API.
- Marked `@pytest.mark.integration`, excluded from the default `pytest` run.
- Each fixture in `tests/integration/conftest.py` (`live_db`, `live_qdrant`,
  `live_ollama`) **skips** (not fails) the tests that need it when that
  service isn't reachable — a stopped Docker container should never look
  like a broken test suite.

Run with:
```bash
make up-full       # start Postgres, Qdrant, Ollama and the app
pytest -m integration -v
```

## Coverage

```bash
pytest --cov=. --cov-report=term-missing
```
Coverage is a signal for finding untested branches (especially error
handling paths), not a target to chase to 100% — some branches (e.g. a
specific external API failure mode) are hard to trigger without mocking
in ways that reduce test value.

## Adding new tests

- New engine logic → `tests/unit/`, using the shared `db_session` fixture
  from `tests/unit/conftest.py` (just add `db_session` as a test
  parameter — no need to redefine the fixture).
- New cross-service behavior → `tests/integration/`, marked
  `@pytest.mark.integration`, using `live_db`/`live_qdrant`/`live_ollama`
  as needed.