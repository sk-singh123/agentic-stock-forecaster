"""
Create all database tables from the ORM models.

This was a gap in Phase 3: Base.metadata knows about a table only once
its model module has been imported somewhere. This script imports every
model (via database.models) and calls create_all — run it once after
Postgres is up, and again any time a new model is added.

For a real production system you'd use Alembic migrations (the
database/migrations/ folder is reserved for that) so schema changes are
versioned and reversible. create_all() is the right tool for local dev;
we'll revisit this with Alembic in a later phase if the schema needs to
evolve after data already exists.

Usage:
    python scripts/init_db.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database import models  # noqa: F401, E402  (import registers every table on Base.metadata)
from database.session import Base, engine  # noqa: E402


def main() -> None:
    Base.metadata.create_all(bind=engine)
    tables = sorted(Base.metadata.tables.keys())
    print(f"Created/verified {len(tables)} table(s):")
    for t in tables:
        print(f"  - {t}")


if __name__ == "__main__":
    main()