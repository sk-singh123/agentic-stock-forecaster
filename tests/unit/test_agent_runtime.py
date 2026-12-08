"""Agent runtime: trace, node retries and time limits, LLM budget, draft-only portfolio."""

import json
import time
from datetime import date

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import agents.runtime as runtime
import database.models  # noqa: F401 - registers every table on Base
from agents.runtime import AgentRequest, NodeTimeout, Tracer, run_agent
from analysis import snapshot
from config.settings import settings
from database.session import Base
from llm import LLMUnavailable, chat
from llm.client import call_budget
from tests.snapshot_fixture import write_snapshot

REQUEST = dict(universe=["AAPL", "MSFT", "JPM"], start_date=date(2024, 1, 1), end_date=date(2026, 12, 4))


@pytest.fixture
def threaded_db():
    # Nodes run in worker threads, so every thread must see the same in-memory database.
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


@pytest.fixture
def offline(tmp_path, monkeypatch):
    folder = write_snapshot(tmp_path / "snap", {"AAPL": "Technology", "MSFT": "Technology", "JPM": "Financials",
                                                "SPY": "Benchmark"}, start="2023-06-01")
    monkeypatch.setattr(settings, "demo_mode", True)
    monkeypatch.setattr(settings, "data_snapshot_dir", str(folder))
    monkeypatch.setattr(settings, "llm_provider", "none")
    snapshot._load.cache_clear()
    yield tmp_path
    snapshot._load.cache_clear()


def test_request_rejects_bad_tickers_and_short_history():
    with pytest.raises(ValidationError, match="not valid ticker"):
        AgentRequest(**{**REQUEST, "universe": ["AAPL", "DROP TABLE"]})
    with pytest.raises(ValidationError, match="400 calendar days"):
        AgentRequest(**{**REQUEST, "start_date": date(2026, 6, 1)})
    assert AgentRequest(**{**REQUEST, "universe": ["aapl", "AAPL", "msft"]}).universe == ["AAPL", "MSFT"]


def test_transient_node_failure_is_retried_and_both_attempts_are_traced():
    tracer = Tracer("run-1", AgentRequest(**REQUEST))
    attempts = []

    def flaky(state):
        attempts.append(1)
        if len(attempts) == 1:
            raise OperationalError("select 1", {}, Exception("database is locked"))
        return {"shortlist": ["AAPL"]}

    assert tracer.wrap("screening", flaky)({"universe": ["AAPL"]}) == {"shortlist": ["AAPL"]}
    assert [n["status"] for n in tracer.trace["nodes"]] == ["retrying", "ok"]
    assert tracer.trace["path"] == ["screening"]


def test_a_non_transient_error_is_not_retried():
    tracer = Tracer("run-2", AgentRequest(**REQUEST))
    with pytest.raises(KeyError):
        tracer.wrap("risk", lambda state: {}["missing"])({})
    assert len(tracer.trace["nodes"]) == 0 or tracer.trace["nodes"][-1]["attempt"] == 1


def test_stuck_node_stops_the_run_at_its_time_limit(monkeypatch):
    monkeypatch.setitem(runtime.NODE_TIMEOUT_S, "forecasting", 0.2)
    tracer = Tracer("run-3", AgentRequest(**REQUEST))
    started = time.perf_counter()
    with pytest.raises(NodeTimeout, match="longer than 0.2 s"):
        tracer.wrap("forecasting", lambda state: time.sleep(2))({})
    assert time.perf_counter() - started < 1.5
    assert tracer.trace["nodes"][-1]["status"] == "timeout"


def test_llm_budget_refuses_the_call_after_the_limit(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr(settings, "llm_call_log", "")
    monkeypatch.setattr(settings, "llm_cache_enabled", False)  # cached answers don't spend budget

    class Reply:
        status_code = 200

        def json(self):
            return {"message": {"content": "ok"}}

    monkeypatch.setattr("llm.client.requests.post", lambda *a, **k: Reply())
    token = call_budget.set({"limit": 2, "used": 0})
    try:
        chat([{"role": "user", "content": "hi"}], purpose="t")
        chat([{"role": "user", "content": "hi"}], purpose="t")
        with pytest.raises(LLMUnavailable, match="budget of 2 LLM calls is used up"):
            chat([{"role": "user", "content": "hi"}], purpose="t")
    finally:
        call_budget.reset(token)


def test_offline_run_traces_every_node_and_only_drafts_the_portfolio(threaded_db, offline):
    request = AgentRequest(**{**REQUEST, "max_weight": 0.60})
    out = run_agent(request, threaded_db, run_id="offline-1", trace_dir=offline / "traces")

    assert out["status"] == "completed"
    trace = json.loads((offline / "traces/offline-1.json").read_text())
    assert trace["path"] == ["data", "screening", "correlation", "graph_build", "forecasting", "portfolio",
                             "risk", "critic", "rag_check", "finalize"]
    assert all(n["latency_ms"] >= 0 and "input" in n for n in trace["nodes"])
    assert trace["llm"] == {"calls": 0, "failed": 0, "cost_usd": 0, "budget": 12, "budget_used": 0}
    portfolio = out["result"]["portfolio"]
    assert portfolio["status"] == "draft_awaiting_approval", (portfolio, out["result"]["screening_summary"])
    assert max(portfolio["weights"].values()) <= 0.60 + 1e-9
    assert sum(portfolio["weights"].values()) == pytest.approx(1.0)
    assert out["result"]["skipped_steps"]["explainer"].startswith("LLM steps are turned off")

    # The risk block: Method 2 populated, Method 1 skipped with a reason in light mode, same numbers in the trace.
    risk = out["result"]["portfolio_risk"]
    assert risk["status"] == "ok" and set(risk["var"]) >= {"ewma_normal", "historical", "fhs", "fhs_evt", "garch_evt"}
    for levels in risk["var"].values():
        assert all(e["es"] >= e["var"] > 0 for e in levels.values()) and {"0.01", "0.001"} <= set(levels)
    assert {"xi", "beta", "u", "n_exceedances", "fallback"} <= set(risk["evt"])
    assert risk["traffic_light"]["colour"] in ("green", "yellow", "red")
    assert "light mode" in risk["breach_model"]["reason"] and risk["exposure"]["status"] == "skipped"
    assert "light mode" in out["result"]["skipped_steps"]["breach_model"]
    assert trace["portfolio_risk"]["headline"] == risk["headline"]
    assert "chart" not in risk  # 70 KB of daily series that every API poll would carry


def test_portfolio_refuses_a_cap_that_cannot_sum_to_one():
    from agents.nodes.portfolio_node import make_portfolio_node
    update = make_portfolio_node(db=None)({"shortlist": ["AAPL", "MSFT", "JPM"], "max_weight": 0.30, "log": []})
    assert update["portfolio"] == {"status": "not_built",
                                   "reason": "3 stocks with a 30% cap can't add up to 100%; "
                                             "widen the universe or raise the cap."}
