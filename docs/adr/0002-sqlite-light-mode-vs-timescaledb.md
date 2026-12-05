# ADR 0002: SQLite in light mode, TimescaleDB for the full stack

Status: accepted, December 2026

## Context

The project was built on PostgreSQL with TimescaleDB. The public demo runs on a free Hugging Face Space: 2 vCPU, 16 GB RAM, no extra services, and disk that resets when the Space sleeps.

## Decision

One `DATABASE_URL` setting picks the database. The Space image sets it to a SQLite file. `docker compose --profile full` runs TimescaleDB and leaves it empty, so the app uses the PostgreSQL settings. The ORM code doesn't change. I already kept the upsert code portable (plain ORM queries, no `ON CONFLICT`) because the unit tests have always run on SQLite. The schema comes from Alembic migrations, and the same baseline migration runs on both databases.

## What I didn't choose

- **A managed Postgres for the Space.** It would make the demo depend on a second service, a secret and a free tier that can disappear. The demo has to work for anyone at any time.
- **Postgres inside the Space container.** That's possible, but it's two processes in one container, a slower cold start and more memory for no real gain at demo scale.
- **Dropping the database in light mode.** The API needs somewhere to keep runs and approvals, and SQLite costs nothing.

## Consequences

- SQLite allows one writer at a time. I set a 30 s busy timeout and `API_MAX_CONCURRENT_RUNS=1` in light mode. The load test (RESULTS.md) measures reads and reused runs, not many concurrent agent runs writing price rows.
- Space storage is wiped on restart, so stored runs and approvals there are temporary. The bundled data snapshot is part of the image, so the demo itself never loses its data.
- TimescaleDB hypertables only matter at a scale this project doesn't reach. I keep it in the full stack because the original build used it, and I haven't re-tested it live in this upgrade (see RESULTS.md, "not verified").
