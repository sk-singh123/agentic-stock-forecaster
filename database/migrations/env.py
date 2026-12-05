"""Alembic environment: targets every ORM model, using the app's own database URL."""

from alembic import context
from sqlalchemy import create_engine

import database.models  # noqa: F401 - registers every table on Base.metadata
import database.run_store  # noqa: F401 - analysis_runs
from config.settings import settings
from database.session import Base

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(url=settings.database_url, target_metadata=target_metadata, literal_binds=True,
                      render_as_batch=settings.database_url.startswith("sqlite"))
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = context.config.attributes.get("connection")
    if connectable is None:
        connectable = create_engine(settings.database_url).connect()
    # SQLite can't ALTER most things in place; batch mode rebuilds the table instead.
    context.configure(connection=connectable, target_metadata=target_metadata,
                      render_as_batch=connectable.dialect.name == "sqlite")
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
