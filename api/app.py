"""
REST API around the agent.

    POST /v1/runs                 start a run (202), or reuse an identical recent one (200)
    GET  /v1/runs/{id}            status and result
    GET  /v1/runs/{id}/trace      the per-node JSON trace
    POST /v1/runs/{id}/approve    a person signs off the draft portfolio -> "recommended"
    POST /v1/runs/{id}/ask        follow-up question; the agent calls one tool
    GET  /v1/health               database, snapshot and LLM status

Run:  uvicorn api.main:app --port 8000      Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import text

from agents.runtime import TRACE_DIR, AgentRequest
from config.settings import settings
from database.run_repository import ApprovalRefused, RunNotFound, RunRepository

log = logging.getLogger("api")
VERSION = "1.1.0"


class RunAccepted(BaseModel):
    run_id: str
    status: str
    reused: bool = Field(description="True when an identical request from the last few hours was reused")
    links: dict[str, str]


class Approval(BaseModel):
    reviewer: str = Field(min_length=2, max_length=120)
    note: str | None = Field(None, max_length=1000)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class TokenBucket:
    """Per-client request budget: `rate` requests per minute, refilled continuously."""

    def __init__(self, rate_per_minute: int):
        self.capacity = float(rate_per_minute)
        self.refill_per_s = rate_per_minute / 60.0
        self._state: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def take(self, client: str) -> float:
        """Spend one token. Returns 0 if allowed, otherwise seconds until the next token."""
        with self._lock:
            now = time.monotonic()
            tokens, stamp = self._state.get(client, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - stamp) * self.refill_per_s)
            if tokens >= 1:
                self._state[client] = (tokens - 1, now)
                return 0.0
            self._state[client] = (tokens, now)
            return (1 - tokens) / self.refill_per_s


def fingerprint(request: AgentRequest) -> str:
    try:
        from analysis import snapshot
        data_version = snapshot.manifest().get("end") if settings.demo_mode else "live"
    except Exception:  # noqa: BLE001 - no snapshot just means "live data"
        data_version = "live"
    payload = {"request": json.loads(request.model_dump_json()), "data": data_version,
               "llm": settings.llm_provider, "demo": settings.demo_mode}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def default_runner(request: AgentRequest, run_id: str) -> dict:
    from agents.runtime import run_agent
    from database.session import SessionLocal
    with SessionLocal() as db:
        return run_agent(request, db, run_id=run_id)


def default_chat_session(run: dict):
    from agents.chat import ChatSession
    from database.session import SessionLocal
    return ChatSession(SessionLocal(), run["request"]["universe"], run.get("result"))


def create_app(repository: RunRepository | None = None,
               runner: Callable[[AgentRequest, str], dict] = default_runner,
               migrate: bool = True, chat_session: Callable[[dict], object] = default_chat_session) -> FastAPI:
    if repository is None:
        from database.session import SessionLocal
        repository = RunRepository(SessionLocal)
    if migrate:
        from database.migrate import upgrade_to_head
        upgrade_to_head()

    app = FastAPI(title="Agentic Stock Forecaster API", version=VERSION,
                  description="Starts agent runs over a stock universe and returns screening, forecasts, risk, "
                              "critic notes and a draft portfolio. Research tool, not investment advice.")
    workers = ThreadPoolExecutor(max_workers=max(1, settings.api_max_concurrent_runs), thread_name_prefix="run")
    in_flight = {"count": 0}
    in_flight_lock = threading.Lock()
    max_in_flight = 4 * max(1, settings.api_max_concurrent_runs)
    bucket = TokenBucket(settings.api_rate_limit_per_minute)
    keys = {k.strip() for k in settings.api_keys.split(",") if k.strip()}

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        log.info(json.dumps({"method": request.method, "path": request.url.path, "status": response.status_code,
                             "ms": round((time.perf_counter() - started) * 1000, 1),
                             "client": request.client.host if request.client else None}))
        return response

    def guard(request: Request) -> str:
        """API key (when API_KEYS is set) and per-client rate limit."""
        key = request.headers.get("x-api-key", "")
        if keys and key not in keys:
            raise HTTPException(401, "Missing or wrong X-API-Key header.")
        client = key or (request.client.host if request.client else "unknown")
        wait = bucket.take(client)
        if wait:
            raise HTTPException(429, f"Rate limit is {settings.api_rate_limit_per_minute} requests/minute. "
                                     f"Try again in {wait:.1f} s.", headers={"Retry-After": str(int(wait) + 1)})
        return client

    def execute(run_id: str, request: AgentRequest) -> None:
        try:
            repository.mark(run_id, "running")
            outcome = runner(request, run_id)
            trace = outcome.get("trace", {})
            result = {**outcome["result"], "trace_summary": {k: trace.get(k) for k in ("path", "total_ms", "llm")}}
            repository.mark(run_id, outcome["status"], result=result)
        except Exception as exc:  # noqa: BLE001 - a crashed run is reported, never lost
            log.exception("run %s crashed", run_id)
            repository.mark(run_id, "failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            with in_flight_lock:
                in_flight["count"] -= 1

    def links(run_id: str) -> dict[str, str]:
        return {"self": f"/v1/runs/{run_id}", "trace": f"/v1/runs/{run_id}/trace",
                "approve": f"/v1/runs/{run_id}/approve"}

    @app.post("/v1/runs", response_model=RunAccepted, status_code=202,
              responses={200: {"model": RunAccepted, "description": "Identical recent run reused"}})
    def start_run(body: AgentRequest, response: Response, client: str = Depends(guard)):
        digest = fingerprint(body)
        reusable = repository.find_reusable(digest, settings.api_cache_ttl_s)
        if reusable:
            response.status_code = 200
            return RunAccepted(run_id=reusable["run_id"], status=reusable["status"], reused=True,
                               links=links(reusable["run_id"]))
        with in_flight_lock:
            if in_flight["count"] >= max_in_flight:
                raise HTTPException(503, f"{in_flight['count']} runs are already queued or running. "
                                         "Try again in a minute.", headers={"Retry-After": "60"})
            in_flight["count"] += 1
        run_id = str(uuid.uuid4())
        repository.create(run_id, digest, json.loads(body.model_dump_json()))
        workers.submit(execute, run_id, body)
        return RunAccepted(run_id=run_id, status="queued", reused=False, links=links(run_id))

    @app.get("/v1/runs/{run_id}")
    def get_run(run_id: str, client: str = Depends(guard)):
        try:
            return repository.get(run_id)
        except RunNotFound:
            raise HTTPException(404, f"No run with id {run_id}.")

    @app.get("/v1/runs/{run_id}/trace")
    def get_trace(run_id: str, client: str = Depends(guard)):
        try:
            uuid.UUID(run_id)
        except ValueError:
            raise HTTPException(404, f"No run with id {run_id}.")
        path = Path(TRACE_DIR) / f"{run_id}.json"
        if not path.exists():
            raise HTTPException(404, "No trace yet: the run is queued, still running, or was never started.")
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

    @app.post("/v1/runs/{run_id}/approve")
    def approve(run_id: str, body: Approval, client: str = Depends(guard)):
        try:
            return repository.approve(run_id, body.reviewer, body.note)
        except RunNotFound:
            raise HTTPException(404, f"No run with id {run_id}.")
        except ApprovalRefused as exc:
            raise HTTPException(409, str(exc))

    sessions: dict[str, object] = {}
    sessions_lock = threading.Lock()

    @app.post("/v1/runs/{run_id}/ask")
    def ask(run_id: str, body: Question, client: str = Depends(guard)):
        """Follow-up question about a finished run; the agent calls one tool instead of re-running."""
        try:
            run = repository.get(run_id)
        except RunNotFound:
            raise HTTPException(404, f"No run with id {run_id}.")
        if run["status"] not in ("completed", "recommended", "completed_no_candidates"):
            raise HTTPException(409, f"Run is '{run['status']}'; ask again once it has finished.")
        with sessions_lock:
            if run_id not in sessions:
                if len(sessions) >= 50:  # keep memory bounded on a small host
                    sessions.pop(next(iter(sessions)))
                sessions[run_id] = chat_session(run)
            session = sessions[run_id]
        turn = session.ask(body.question)
        return {k: turn[k] for k in ("tool", "args", "router", "steps", "answer")}

    @app.get("/v1/health")
    def health():
        checks = {"api": "ok", "version": VERSION, "llm_provider": settings.llm_provider,
                  "demo_mode": settings.demo_mode}
        try:
            with repository._sessions() as db:
                db.execute(text("select 1"))
            checks["database"] = "ok"
        except Exception as exc:  # noqa: BLE001
            checks["database"] = f"unreachable ({type(exc).__name__})"
        try:
            from analysis import snapshot
            checks["snapshot_through"] = snapshot.manifest().get("end")
        except Exception:  # noqa: BLE001
            checks["snapshot_through"] = None
        healthy = checks["database"] == "ok"
        return JSONResponse(checks, status_code=200 if healthy else 503)

    app.state.repository = repository
    return app
