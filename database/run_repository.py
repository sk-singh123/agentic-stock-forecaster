"""
The one place API runs are read and written. The API, the background worker and
the tests go through RunRepository; nothing else touches the agent_runs table.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import sessionmaker

from database.models.agent_run import AgentRun

FINISHED = ("completed", "completed_no_candidates")


class RunNotFound(LookupError):
    pass


class ApprovalRefused(ValueError):
    pass


def _as_dict(row: AgentRun) -> dict:
    return {"run_id": row.run_id, "status": row.status, "request": json.loads(row.request_json),
            "result": json.loads(row.result_json) if row.result_json else None, "error": row.error,
            "approval": {"approved_by": row.approved_by, "note": row.approval_note,
                         "approved_at": row.approved_at.isoformat() if row.approved_at else None},
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None}


class RunRepository:
    def __init__(self, session_factory: sessionmaker):
        self._sessions = session_factory

    def create(self, run_id: str, fingerprint: str, request: dict) -> dict:
        with self._sessions.begin() as db:
            row = AgentRun(run_id=run_id, fingerprint=fingerprint, status="queued",
                           request_json=json.dumps(request, default=str))
            db.add(row)
            db.flush()
            return _as_dict(row)

    def mark(self, run_id: str, status: str, result: dict | None = None, error: str | None = None) -> None:
        with self._sessions.begin() as db:
            row = db.get(AgentRun, run_id)
            if row is None:
                raise RunNotFound(run_id)
            row.status = status
            if result is not None:
                row.result_json = json.dumps(result, default=str)
            if error is not None:
                row.error = error[:2000]

    def get(self, run_id: str) -> dict:
        with self._sessions() as db:
            row = db.get(AgentRun, run_id)
            if row is None:
                raise RunNotFound(run_id)
            return _as_dict(row)

    def find_reusable(self, fingerprint: str, max_age_s: int) -> dict | None:
        """A finished, or still running, run for the same request that's young enough to reuse."""
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=max_age_s)
        with self._sessions() as db:
            row = (db.query(AgentRun)
                   .filter(AgentRun.fingerprint == fingerprint,
                           AgentRun.status.in_((*FINISHED, "queued", "running", "recommended")))
                   .order_by(AgentRun.created_at.desc()).first())
            if row is None:
                return None
            created = row.created_at if row.created_at.tzinfo else row.created_at.replace(tzinfo=timezone.utc)
            return _as_dict(row) if created >= cutoff else None

    def approve(self, run_id: str, reviewer: str, note: str | None) -> dict:
        with self._sessions.begin() as db:
            row = db.get(AgentRun, run_id)
            if row is None:
                raise RunNotFound(run_id)
            if row.status != "completed":
                raise ApprovalRefused(f"Run is '{row.status}'; only a completed run can be approved.")
            result = json.loads(row.result_json or "{}")
            portfolio = result.get("portfolio") or {}
            if portfolio.get("status") != "draft_awaiting_approval":
                raise ApprovalRefused("This run has no draft portfolio to approve: "
                                      f"{portfolio.get('reason') or 'no stocks passed screening'}.")
            portfolio["status"] = "recommended"
            result["portfolio"] = portfolio
            row.result_json = json.dumps(result, default=str)
            row.status = "recommended"
            row.approved_by, row.approval_note = reviewer, note
            row.approved_at = datetime.now(timezone.utc)
            db.flush()
            return _as_dict(row)

    def recent(self, limit: int = 20) -> list[dict]:
        with self._sessions() as db:
            rows = db.query(AgentRun).order_by(AgentRun.created_at.desc()).limit(limit).all()
            return [{k: v for k, v in _as_dict(r).items() if k != "result"} for r in rows]
