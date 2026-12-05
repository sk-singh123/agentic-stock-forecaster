from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.explanation_log import ExplanationLog
from database.models.financial_metric import FinancialMetric
from database.session import Base
from rag.explainer import StockExplainer


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


class FakeEmbeddingClient:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t))] * 3 for t in texts]


class FakeVectorStore:
    def __init__(self):
        self.points: dict[str, dict] = {}
        self.ensure_collection_called = False

    def ensure_collection(self) -> None:
        self.ensure_collection_called = True

    def upsert(self, points: list[dict]) -> None:
        for p in points:
            self.points[p["id"]] = p

    def search(self, query_vector, top_k=5, symbol_filter=None):
        matched = [
            p for p in self.points.values()
            if symbol_filter is None or p["payload"]["symbol"] == symbol_filter
        ]
        return [{"id": p["id"], "score": 0.9, "payload": p["payload"]} for p in matched[:top_k]]


def _make_explainer(db_session):
    explainer = StockExplainer(db_session, vector_store=FakeVectorStore(), embedding_client=FakeEmbeddingClient())
    explainer._call_llm = lambda prompt: f"FAKE_LLM_RESPONSE based on: {prompt[:40]}"
    return explainer


def test_gather_symbol_data_pulls_from_all_sources(db_session):
    db_session.add(FinancialMetric(symbol="AAPL", period_end=date(2025, 12, 31), period_type="annual", metric_name="net_margin", value=0.25))
    db_session.commit()

    explainer = _make_explainer(db_session)
    data = explainer.gather_symbol_data("AAPL")

    assert data["metrics"] == {"net_margin": 0.25}
    assert data["indicators"] == {}
    assert data["risk"] == {}
    assert data["screening"] is None
    assert data["forecasts"] == {}


def test_index_symbol_builds_and_stores_documents(db_session):
    db_session.add(FinancialMetric(symbol="AAPL", period_end=date(2025, 12, 31), period_type="annual", metric_name="net_margin", value=0.25))
    db_session.commit()

    explainer = _make_explainer(db_session)
    n = explainer.index_symbol("AAPL")

    assert n == 1
    assert explainer.store.ensure_collection_called is True
    assert len(explainer.store.points) == 1


def test_index_symbol_returns_zero_when_nothing_to_index(db_session):
    explainer = _make_explainer(db_session)
    n = explainer.index_symbol("GHOST")
    assert n == 0
    assert len(explainer.store.points) == 0


def test_index_symbol_is_idempotent_in_point_count(db_session):
    db_session.add(FinancialMetric(symbol="AAPL", period_end=date(2025, 12, 31), period_type="annual", metric_name="net_margin", value=0.25))
    db_session.commit()

    explainer = _make_explainer(db_session)
    explainer.index_symbol("AAPL")
    explainer.index_symbol("AAPL")

    assert len(explainer.store.points) == 1


def test_build_prompt_includes_retrieved_facts():
    explainer = StockExplainer.__new__(StockExplainer)
    prompt = explainer.build_prompt("AAPL", "Is this healthy?", ["AAPL's net margin is 25.0%."])
    assert "AAPL's net margin is 25.0%." in prompt
    assert "Is this healthy?" in prompt
    assert "AAPL" in prompt


def test_build_prompt_handles_no_retrieved_facts():
    explainer = StockExplainer.__new__(StockExplainer)
    prompt = explainer.build_prompt("AAPL", "Is this healthy?", [])
    assert "no indexed facts found" in prompt


def test_explain_retrieves_indexed_facts_and_logs(db_session):
    db_session.add(FinancialMetric(symbol="AAPL", period_end=date(2025, 12, 31), period_type="annual", metric_name="net_margin", value=0.25))
    db_session.commit()

    explainer = _make_explainer(db_session)
    explainer.index_symbol("AAPL")

    answer = explainer.explain("AAPL", "Is this healthy?")

    assert "FAKE_LLM_RESPONSE" in answer
    logged = db_session.query(ExplanationLog).one()
    assert logged.symbol == "AAPL"
    assert logged.question == "Is this healthy?"
    assert logged.response == answer


def test_explain_only_retrieves_facts_for_the_requested_symbol(db_session):
    db_session.add(FinancialMetric(symbol="AAPL", period_end=date(2025, 12, 31), period_type="annual", metric_name="net_margin", value=0.25))
    db_session.add(FinancialMetric(symbol="MSFT", period_end=date(2025, 12, 31), period_type="annual", metric_name="net_margin", value=0.40))
    db_session.commit()

    explainer = _make_explainer(db_session)
    explainer.index_symbol("AAPL")
    explainer.index_symbol("MSFT")

    captured = {}
    def fake_call_llm(prompt):
        captured["prompt"] = prompt
        return "ok"
    explainer._call_llm = fake_call_llm

    explainer.explain("AAPL", "How healthy is this company?")

    assert "25.0%" in captured["prompt"]
    assert "40.0%" not in captured["prompt"]