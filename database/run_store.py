"""Portable JSON run persistence with one short-lived transaction per write."""
from analysis.serialization import dumps
import os
from pathlib import Path
from sqlalchemy import Column, String, Text, DateTime, func
from database.session import Base


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"
    run_id = Column(String(36), primary_key=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    payload = Column(Text, nullable=False)


def persist(context, directory="data/runs"):
    raw = dumps(context.snapshot())
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{context.run_id}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(raw, encoding="utf-8")
    temporary.replace(path)
    from config.settings import settings
    if os.getenv("PERSIST_POSTGRES", str(settings.persist_postgres)).lower() == "true":
        from database.session import SessionLocal, engine
        AnalysisRun.__table__.create(engine, checkfirst=True)
        with SessionLocal.begin() as db:
            db.merge(AnalysisRun(run_id=context.run_id, payload=raw))
    return str(path)
