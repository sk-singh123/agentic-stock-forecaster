# Runbook

How to install, configure, upgrade and roll back, and what to do when something breaks. Commands are from the repository root.

## Install

Light mode (one container, no other services):

```bash
docker build -t agentic-stock-forecaster .
docker run -p 7860:7860 agentic-stock-forecaster        # dashboard on http://localhost:7860
```

Full local stack (TimescaleDB, Qdrant, Ollama):

```bash
cp .env.example .env                                     # then fill in keys
docker compose --profile full up -d
docker compose exec ollama ollama pull qwen3:4b
docker compose exec app-full python scripts/init_db.py   # migrations
```

Without Docker: Python 3.12, `pip install -r requirements-lock.txt`, then `streamlit run dashboard/app.py` or `uvicorn api.main:app`.

## Configure

Everything is an environment variable (see `.env.example`). The ones that change behaviour most:

| Variable | Light mode | Full stack |
|---|---|---|
| `DEMO_MODE` | `true` (bundled snapshot) | `false` (Yahoo) |
| `DATABASE_URL` | `sqlite:///data/runs/app.db` | empty, uses `POSTGRES_*` |
| `QDRANT_MODE` | `local` | `server` |
| `EMBEDDING_PROVIDER` | `hash` | `ollama` |
| `LLM_PROVIDER` | `none`, `groq` or `gemini` | `ollama` |
| `API_KEYS` | set this before exposing the API | same |

A new customer is a new folder under `customers/` (see `docs/ONBOARDING.md`). That needs no code change.

## Upgrade

```bash
git pull
pip install -r requirements-lock.txt
python scripts/init_db.py        # applies any new Alembic migration
pytest -q                        # should match the count in RESULTS.md
```

On the Space, push to `main`. The sync workflow rebuilds it.

## Roll back

```bash
git checkout v1.0.0                       # or the last tag that worked
alembic downgrade <revision>              # only if the newer release added a migration
```

Check `database/migrations/versions/` for which revision each release added. On the Space, use "Factory reboot" after pushing the older commit.

## Common failures

**Yahoo rate-limits or blocks requests.** Logs show `rate-limited` or `YFRateLimitError`. The provider cache retries with backoff, then serves the last cached copy. The dashboard falls back to the bundled snapshot and says so in the sidebar. If it lasts: wait an hour, or switch the source to "Bundled snapshot". For a firm, the real fix is a licensed data feed.

**An LLM provider is down or the key is wrong.** The sidebar and the API name the problem, for example "Groq rejected the API key (HTTP 401)" or "ollama did not answer after 2 attempts". Runs still finish, with the explanation, sentiment and Ask steps marked skipped. Fix the key, wait, or set `LLM_PROVIDER=none` so nobody waits on timeouts.

**Ollama is running but the model isn't pulled.** The message reads "doesn't know model 'qwen3:4b' (HTTP 404)". Run `ollama pull qwen3:4b`.

**India forecasts show a calendar warning.** "NSE holidays are only verified through 2026" means forecast dates past that year are plain weekdays. When NSE publishes its holiday circular (usually mid-December), upgrade the calendar package:

```bash
pip install -U pandas-market-calendars
python -c "import pandas_market_calendars as m, pandas as pd; print(max(pd.Timestamp(d).year for d in m.get_calendar('NSE').adhoc_holidays))"
```

If the new year shows up, pin that version in `requirements-core.txt`, regenerate the lock (`uv pip compile requirements-core.txt -o requirements-lock.txt`) and run the tests. If the package hasn't caught up yet, the weekday fallback keeps working, and the warning tells users.

**"database is locked" in light mode.** Two runs tried to write to SQLite at once. Writers wait up to 30 s, and the runtime retries the node once. If it keeps happening, keep `API_MAX_CONCURRENT_RUNS=1` or move to Postgres.

**A run stops with `stopped_timeout`.** One node passed its time limit (`agents/runtime.py`, `NODE_TIMEOUT_S`). This is usually forecasting on a large universe. Use fewer stocks per run or raise the limit for that node.

**The Space shows "Building" for a long time or restarts.** Free Spaces sleep after inactivity and wipe local storage. The first request after sleep rebuilds caches (about 30 to 60 s). Stored runs and approvals from before the restart are gone. That's expected in light mode.

## Rotating API keys

1. Make the new key at the provider (Finnhub, Alpha Vantage, Groq or Gemini).
2. Put it in `.env` locally, in the Space's Secrets, and in the GitHub repository secrets if CI uses it.
3. Restart the app (Space: "Restart"). Settings are read at start-up.
4. Revoke the old key at the provider.
5. Check: `python scripts/check_live_providers.py` or the weekly CI run.

Never put a real key in `.env.example`, a commit or an issue. CI runs `detect-secrets` on every push and pull request, and fails if it finds anything new.
