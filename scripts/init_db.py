"""
Create or upgrade every table through the Alembic migrations in database/migrations/.

Works against whatever DATABASE_URL (or POSTGRES_*) points at. Run it once after the
database is up, and again after pulling a change that adds a migration.

Usage:
    python scripts/init_db.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import inspect  # noqa: E402

from database.migrate import upgrade_to_head  # noqa: E402
from database.session import engine  # noqa: E402


def main() -> None:
    upgrade_to_head()
    tables = sorted(t for t in inspect(engine).get_table_names() if t != "alembic_version")
    print(f"Database at the latest migration, {len(tables)} table(s):")
    for t in tables:
        print(f"  - {t}")


if __name__ == "__main__":
    main()