"""
Real integration tests against live Postgres/Qdrant/Ollama and the real
yfinance API. These are the pytest-native, discoverable version of what
scripts/run_full_pipeline.py and scripts/run_agent.py have already proven
manually on a real machine — formalized here so they're re-runnable,
markable, and (optionally) wireable into CI with a real Postgres/Qdrant
service alongside it.

Excluded from the default `pytest` run (see pytest.ini's addopts).
Run explicitly with:
    pytest -m integration -v
"""

from datetime import date

import pytest

pytestmark = pytest.mark.integration


def test_collect_and_compute_metrics_against_live_postgres(live_db):
    from data_collection.sources.yfinance_source import YFinanceCollector
    from data_collection.sources.yfinance_financials_source import YFinanceFinancialsCollector
    from financial_metrics.engine import MetricsEngine

    symbol = "AAPL"

    n_prices = YFinanceCollector().collect_and_store(symbol, date(2024, 1, 1), date.today(), live_db)
    assert n_prices > 0, "expected real price rows from yfinance — check network/curl_cffi setup"

    n_financials = YFinanceFinancialsCollector().collect_and_store(symbol, live_db)
    assert n_financials > 0, "expected real financial line items from yfinance"

    n_metrics = MetricsEngine(live_db).compute_and_store_all(symbol)
    assert n_metrics > 0, "expected computable metrics from the collected line items"


def test_agent_graph_runs_end_to_end_with_real_conditional_branching(live_db):
    """The Phase 14 graph, invoked for real — proves the conditional branches
    actually fire against real screening results, not just their unit-tested
    routing logic in isolation."""
    from agents.graph import build_pipeline_graph

    compiled = build_pipeline_graph(live_db)
    result = compiled.invoke(
        {
            "universe": ["AAPL", "MSFT"],
            "benchmark": "SPY",
            "start_date": date(2024, 1, 1),
            "end_date": date.today(),
            "horizon": 14,
            "correlation_window": 90,
            "risk_window": 252,
            "correlation_threshold": 0.5,
            "question": None,
            "skip_rag": True,  # keep this test's pass/fail independent of Ollama/Qdrant uptime
            "log": [],
            "errors": [],
        }
    )
    assert result["log"], "the graph should log at least one stage"
    last_line = result["log"][-1]
    assert "finalize_node" in last_line or "no_candidates_node" in last_line
    assert isinstance(result.get("errors", []), list)


def test_rag_explainer_against_live_qdrant_and_ollama(live_db, live_qdrant, live_ollama):
    """Only runs if Postgres, Qdrant, AND Ollama are all reachable — otherwise skipped, not failed."""
    from rag.explainer import StockExplainer

    explainer = StockExplainer(live_db, vector_store=live_qdrant)
    n_indexed = explainer.index_symbol("AAPL")
    if n_indexed == 0:
        pytest.skip("No data indexed for AAPL — run the earlier pipeline phases against live_db first")

    answer = explainer.explain("AAPL", "Summarize AAPL's profitability in one sentence.")
    assert isinstance(answer, str)
    assert len(answer) > 0