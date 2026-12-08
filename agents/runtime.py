"""
Runs the LangGraph pipeline with a JSON trace, node retries, node time limits
and an LLM call budget. The API, the CLI and the agent eval all call run_agent().

Trace file: data/runs/traces/<run_id>.json, one entry per node attempt.
"""

from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextvars import copy_context
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy.exc import OperationalError

from llm.client import call_budget, call_collector

TRACE_DIR = Path("data/runs/traces")
TICKER = r"^[A-Z0-9^][A-Z0-9.&=^-]{0,19}$"

# Seconds a node may run before the run is stopped. Forecasting fits several models per stock.
NODE_TIMEOUT_S = {"forecasting": 900, "explainer": 300}
DEFAULT_NODE_TIMEOUT_S = 180
# Only failures that a second try can plausibly fix. Nodes already catch per-stock errors themselves.
TRANSIENT = (ConnectionError, TimeoutError, OperationalError)
MAX_NODE_ATTEMPTS = 2


class AgentRequest(BaseModel):
    universe: list[str] = Field(min_length=2, max_length=30)
    benchmark: str = Field("SPY", pattern=TICKER)
    start_date: date
    end_date: date
    horizon: int = Field(14, ge=1, le=63)
    max_weight: float = Field(0.30, gt=0.0, le=1.0)
    risk_preference: Literal["Conservative", "Balanced", "Growth"] = "Balanced"
    question: str | None = Field(None, max_length=500)
    skip_rag: bool = False
    llm_call_budget: int = Field(12, ge=0, le=50)

    @field_validator("universe")
    @classmethod
    def tickers_look_like_tickers(cls, value):
        import re
        cleaned = list(dict.fromkeys(v.strip().upper() for v in value))
        bad = [v for v in cleaned if not re.match(TICKER, v)]
        if bad:
            raise ValueError(f"not valid ticker symbols: {bad}")
        return cleaned

    @model_validator(mode="after")
    def dates_make_sense(self):
        if (self.end_date - self.start_date).days < 400:
            raise ValueError("need at least ~400 calendar days of history between start_date and end_date")
        return self


class NodeTimeout(RuntimeError):
    pass


def _summarise(value):
    if isinstance(value, dict):
        return {"type": "dict", "keys": len(value), "sample": list(value)[:5]}
    if isinstance(value, (list, tuple)):
        return {"type": "list", "items": len(value), "sample": [str(v)[:40] for v in value[:5]]}
    if isinstance(value, (date, datetime)):
        return str(value)
    text = str(value)
    return text if len(text) <= 120 else text[:117] + "..."


class Tracer:
    def __init__(self, run_id: str, request: AgentRequest):
        self.run_id = run_id
        self.trace = {"run_id": run_id, "request": json.loads(request.model_dump_json()),
                      "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "nodes": [], "path": []}

    def wrap(self, name, fn):
        timeout = NODE_TIMEOUT_S.get(name, DEFAULT_NODE_TIMEOUT_S)

        def traced(state):
            last_error = None
            for attempt in range(1, MAX_NODE_ATTEMPTS + 1):
                calls: list = []
                token = call_collector.set(calls)
                started = time.perf_counter()
                entry = {"node": name, "attempt": attempt,
                         "input": {k: _summarise(v) for k, v in state.items() if k not in ("log",)}}
                try:
                    # Run in a worker so a stuck node can't hang the whole run. The worker can't be
                    # killed, so a timeout ends the run instead of carrying on beside a live thread.
                    pool = ThreadPoolExecutor(max_workers=1)
                    try:
                        update = pool.submit(copy_context().run, fn, state).result(timeout=timeout)
                    finally:
                        pool.shutdown(wait=False)
                    status = "ok"
                except FutureTimeout:
                    entry.update(status="timeout", error=f"{name} took longer than {timeout} s")
                    self._close(entry, started, calls)
                    raise NodeTimeout(entry["error"])
                except TRANSIENT as exc:
                    last_error = exc
                    entry.update(status="retrying" if attempt < MAX_NODE_ATTEMPTS else "failed",
                                 error=f"{type(exc).__name__}: {exc}"[:300])
                    self._close(entry, started, calls)
                    continue
                finally:
                    call_collector.reset(token)
                entry["status"] = status
                entry["output"] = {k: _summarise(v) for k, v in (update or {}).items() if k != "log"}
                self._close(entry, started, calls)
                self.trace["path"].append(name)
                return update
            raise last_error

        return traced

    def _close(self, entry, started, calls):
        entry["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        entry["llm_calls"] = calls
        entry["llm_cost_usd"] = round(sum(c.get("cost_usd") or 0 for c in calls), 6)
        self.trace["nodes"].append(entry)

    def finish(self, status, final_state, budget):
        calls = [c for n in self.trace["nodes"] for c in n["llm_calls"]]
        self.trace.update(
            status=status, finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            total_ms=round(sum(n["latency_ms"] for n in self.trace["nodes"]), 1),
            llm={"calls": len(calls), "failed": sum(not c["ok"] for c in calls),
                 "cost_usd": round(sum(c.get("cost_usd") or 0 for c in calls), 6),
                 "budget": budget["limit"], "budget_used": budget["used"]},
            skipped_steps=final_state.get("skipped_steps", {}), errors=final_state.get("errors", []))
        return self.trace


def run_agent(request: AgentRequest, db, run_id: str | None = None, trace_dir: Path | None = TRACE_DIR) -> dict:
    """Run the pipeline once. Returns {run_id, status, result, trace}; never raises for a node failure."""
    from agents.graph import build_pipeline_graph

    run_id = run_id or str(uuid.uuid4())
    tracer = Tracer(run_id, request)
    budget = {"limit": request.llm_call_budget, "used": 0}
    budget_token = call_budget.set(budget)
    state = {"universe": request.universe, "benchmark": request.benchmark, "start_date": request.start_date,
             "end_date": request.end_date, "horizon": request.horizon, "correlation_window": 90,
             "risk_window": 252, "correlation_threshold": 0.5, "question": request.question,
             "skip_rag": request.skip_rag, "max_weight": request.max_weight,
             "risk_preference": request.risk_preference, "log": [], "errors": []}
    final, status = dict(state), "completed"
    try:
        graph = build_pipeline_graph(db, wrap=tracer.wrap)
        for update in graph.stream(state, stream_mode="values"):
            final = update
        if not final.get("shortlist"):
            status = "completed_no_candidates"
    except NodeTimeout as exc:
        status, final["errors"] = "stopped_timeout", [*final.get("errors", []), str(exc)]
    except Exception as exc:  # noqa: BLE001 - report the failure in the result instead of crashing the caller
        status, final["errors"] = "failed", [*final.get("errors", []), f"{type(exc).__name__}: {exc}"[:500]]
    finally:
        call_budget.reset(budget_token)
    trace = tracer.finish(status, final, budget)
    # The chart's daily series are for the dashboard. In an API reply they'd be most of the bytes.
    report = {k: v for k, v in (final.get("portfolio_risk") or {}).items() if k != "chart"}
    trace["portfolio_risk"] = final["portfolio_risk"] = report
    result = {key: final.get(key) for key in ("shortlist", "screening_summary", "forecasts", "selected_models", "risk_summary",
                                              "portfolio_risk", "portfolio_critique",
                                              "critiques", "portfolio", "explanations", "skipped_steps",
                                              "errors", "log")}
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        (trace_dir / f"{run_id}.json").write_text(json.dumps(trace, indent=1, default=str), encoding="utf-8")
    return {"run_id": run_id, "status": status, "result": result, "trace": trace}
