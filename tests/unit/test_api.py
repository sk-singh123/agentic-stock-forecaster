"""REST API contract: validation, auth, rate limits, run reuse, approval gate, health."""

import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.app import TokenBucket, create_app
from config.settings import settings
from database.run_repository import RunRepository
from database.session import Base

BODY = {"universe": ["AAPL", "MSFT", "JPM", "KO"], "start_date": "2022-01-01", "end_date": "2026-12-04",
        "max_weight": 0.4}


def fake_outcome(request, run_id, portfolio_status="draft_awaiting_approval"):
    weights = {s: round(1 / len(request.universe), 4) for s in request.universe}
    return {"run_id": run_id, "status": "completed",
            "result": {"shortlist": request.universe, "portfolio": {"status": portfolio_status, "weights": weights},
                       "skipped_steps": {"explainer": "LLM steps are turned off (LLM_PROVIDER=none)"}, "errors": []},
            "trace": {"path": ["data", "screening", "finalize"], "total_ms": 12.5, "llm": {"calls": 0}}}


@pytest.fixture
def repo():
    import database.models  # noqa: F401
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return RunRepository(sessionmaker(bind=engine, future=True))


class FakeChat:
    def __init__(self, run):
        self.universe = run["request"]["universe"]
        self.asked = []

    def ask(self, question):
        self.asked.append(question)
        return {"tool": "risk", "args": {"symbol": self.universe[0]}, "router": "rules", "steps": 1,
                "answer": f"Risk for {self.universe[0]}: volatility 0.21.", "result": {}}


def make_client(repo, monkeypatch, runner=fake_outcome, **overrides):
    for key, value in {"api_keys": "", "api_rate_limit_per_minute": 1000, "api_max_concurrent_runs": 1,
                       **overrides}.items():
        monkeypatch.setattr(settings, key, value)
    return TestClient(create_app(repository=repo, runner=runner, migrate=False, chat_session=FakeChat))


def wait_until_finished(client, run_id, headers=None):
    for _ in range(100):
        run = client.get(f"/v1/runs/{run_id}", headers=headers or {}).json()
        if run["status"] not in ("queued", "running"):
            return run
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} never finished")


def test_run_lifecycle_from_queued_to_recommended(repo, monkeypatch):
    client = make_client(repo, monkeypatch)
    started = client.post("/v1/runs", json=BODY)
    assert started.status_code == 202 and started.json()["reused"] is False
    run = wait_until_finished(client, started.json()["run_id"])
    assert run["status"] == "completed"
    assert run["result"]["portfolio"]["status"] == "draft_awaiting_approval"

    approved = client.post(f"/v1/runs/{run['run_id']}/approve", json={"reviewer": "R. Iyer", "note": "Caps checked"})
    assert approved.status_code == 200
    assert approved.json()["status"] == "recommended"
    assert approved.json()["result"]["portfolio"]["status"] == "recommended"
    assert approved.json()["approval"]["approved_by"] == "R. Iyer"


def test_identical_request_reuses_the_finished_run(repo, monkeypatch):
    calls = []
    client = make_client(repo, monkeypatch, runner=lambda r, i: calls.append(i) or fake_outcome(r, i))
    first = client.post("/v1/runs", json=BODY).json()
    wait_until_finished(client, first["run_id"])
    again = client.post("/v1/runs", json=BODY)
    assert again.status_code == 200 and again.json() == {**first, "status": "completed", "reused": True}
    assert len(calls) == 1
    different = client.post("/v1/runs", json={**BODY, "horizon": 20})
    assert different.status_code == 202


def test_invalid_request_is_rejected_with_the_reason(repo, monkeypatch):
    client = make_client(repo, monkeypatch)
    bad = client.post("/v1/runs", json={**BODY, "universe": ["AAPL", "rm -rf /"]})
    assert bad.status_code == 422 and "not valid ticker" in bad.text
    short = client.post("/v1/runs", json={**BODY, "start_date": "2026-10-01"})
    assert short.status_code == 422 and "400 calendar days" in short.text


def test_api_key_is_required_when_configured(repo, monkeypatch):
    client = make_client(repo, monkeypatch, api_keys="team-key-1,team-key-2")
    assert client.post("/v1/runs", json=BODY).status_code == 401
    assert client.post("/v1/runs", json=BODY, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/v1/runs", json=BODY, headers={"X-API-Key": "team-key-2"}).status_code == 202
    assert client.get("/v1/health").status_code == 200  # health stays open for the platform's probe


def test_rate_limit_returns_429_with_retry_after(repo, monkeypatch):
    client = make_client(repo, monkeypatch, api_rate_limit_per_minute=3)
    codes = [client.get("/v1/runs/00000000-0000-4000-8000-000000000000").status_code for _ in range(4)]
    assert codes == [404, 404, 404, 429]
    limited = client.get("/v1/runs/00000000-0000-4000-8000-000000000000")
    assert int(limited.headers["Retry-After"]) >= 1


def test_token_bucket_refills_over_time():
    bucket = TokenBucket(rate_per_minute=600)  # 10 per second
    assert all(bucket.take("ip") == 0 for _ in range(600))
    assert bucket.take("ip") > 0
    time.sleep(0.15)
    assert bucket.take("ip") == 0


def test_approval_is_refused_without_a_draft_portfolio(repo, monkeypatch):
    client = make_client(repo, monkeypatch, runner=lambda r, i: fake_outcome(r, i, portfolio_status="not_built"))
    run_id = client.post("/v1/runs", json=BODY).json()["run_id"]
    wait_until_finished(client, run_id)
    refused = client.post(f"/v1/runs/{run_id}/approve", json={"reviewer": "R. Iyer"})
    assert refused.status_code == 409 and "no draft portfolio" in refused.json()["detail"]


def test_crashed_run_is_reported_not_lost(repo, monkeypatch):
    def crash(request, run_id):
        raise MemoryError("forecasting ran out of memory")

    client = make_client(repo, monkeypatch, runner=crash)
    run = wait_until_finished(client, client.post("/v1/runs", json=BODY).json()["run_id"])
    assert run["status"] == "failed" and "out of memory" in run["error"]


def test_unknown_run_and_trace_are_404(repo, monkeypatch):
    client = make_client(repo, monkeypatch)
    assert client.get("/v1/runs/nope").status_code == 404
    assert client.get("/v1/runs/nope/trace").status_code == 404


def test_health_reports_database_and_llm(repo, monkeypatch):
    client = make_client(repo, monkeypatch, llm_provider="none")
    health = client.get("/v1/health").json()
    assert health["database"] == "ok" and health["llm_provider"] == "none"


def test_openapi_documents_every_endpoint(repo, monkeypatch):
    paths = make_client(repo, monkeypatch).get("/openapi.json").json()["paths"]
    assert set(paths) == {"/v1/runs", "/v1/runs/{run_id}", "/v1/runs/{run_id}/trace",
                          "/v1/runs/{run_id}/approve", "/v1/runs/{run_id}/ask", "/v1/health"}


def test_follow_up_questions_reuse_one_session_per_run(repo, monkeypatch):
    client = make_client(repo, monkeypatch)
    run_id = client.post("/v1/runs", json=BODY).json()["run_id"]
    wait_until_finished(client, run_id)
    first = client.post(f"/v1/runs/{run_id}/ask", json={"question": "How risky is AAPL?"})
    assert first.status_code == 200 and first.json()["tool"] == "risk"
    assert client.post(f"/v1/runs/{run_id}/ask", json={"question": "and next week?"}).status_code == 200
    assert client.post(f"/v1/runs/{run_id}/ask", json={"question": "x" * 600}).status_code == 422
