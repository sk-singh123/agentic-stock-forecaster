"""
SQLAlchemy engine and session factory.

Usage pattern (used directly in scripts and, later, agent nodes):

    from database.session import SessionLocal

    db = SessionLocal()
    try:
        ...
    finally:
        db.close()

`Base` is imported by every model in database/models/ so Alembic can discover
all tables via Base.metadata when we set up migrations later in this phase.
"""

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from config.settings import settings

def _make_engine(url: str):
    if url.startswith("sqlite"):
        db_file = url.split("///", 1)[-1]
        if db_file and db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
        # Streamlit and the API serve requests from worker threads.
        return create_engine(url, future=True, connect_args={"check_same_thread": False, "timeout": 30})
    return create_engine(url, pool_pre_ping=True, future=True, connect_args={"connect_timeout": 5})


engine = _make_engine(settings.database_url)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""

    pass


def get_db() -> Generator[Session, None, None]:
    """Yield a DB session and guarantee it's closed afterward (generator/dependency style)."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
