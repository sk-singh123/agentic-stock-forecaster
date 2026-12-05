"""
Tests the agent graph's routing logic and structure directly:
  - route_after_screening / route_after_rag_check are pure functions,
    tested with plain dicts standing in for state.
  - build_pipeline_graph(db) is tested structurally (correct nodes/edges
    exist) using db=None — safe because node factories only close over
    `db`, they never touch it until the node actually runs, which this
    test doesn't do (no real pipeline execution, no network/DB needed).

Full end-to-end graph EXECUTION (invoke()) requires live Postgres +
yfinance + Ollama/Qdrant, same as scripts/run_full_pipeline.py before it —
verified on the user's machine, not here. What's tested here is that the
graph is wired correctly and would route correctly if invoked.
"""

from agents.graph import build_pipeline_graph
from agents.nodes.explainer_node import route_after_rag_check
from agents.nodes.screening_node import route_after_screening


# --- routing functions (pure) ---


def test_route_after_screening_with_candidates():
    state = {"shortlist": ["AAPL", "MSFT"]}
    assert route_after_screening(state) == "has_candidates"


def test_route_after_screening_with_no_candidates():
    state = {"shortlist": []}
    assert route_after_screening(state) == "no_candidates"


def test_route_after_screening_missing_key_defaults_to_no_candidates():
    assert route_after_screening({}) == "no_candidates"


def test_route_after_rag_check_available():
    assert route_after_rag_check({"rag_available": True}) == "run_rag"


def test_route_after_rag_check_unavailable():
    assert route_after_rag_check({"rag_available": False}) == "skip_rag"


def test_route_after_rag_check_missing_key_defaults_to_skip():
    assert route_after_rag_check({}) == "skip_rag"


# --- graph structure ---


def test_build_pipeline_graph_compiles_without_touching_db():
    """db=None is safe here: node factories only close over db, they don't call
    any db method until the node itself runs — compile() never runs a node."""
    compiled = build_pipeline_graph(db=None)
    assert compiled is not None


def test_graph_contains_every_expected_node():
    compiled = build_pipeline_graph(db=None)
    node_names = set(compiled.get_graph().nodes.keys())
    expected = {
        "__start__", "data", "screening", "no_candidates", "correlation",
        "graph_build", "forecasting", "risk", "rag_check", "explainer",
        "finalize", "__end__",
    }
    assert expected <= node_names


def test_graph_has_conditional_edge_from_screening():
    compiled = build_pipeline_graph(db=None)
    graph_repr = compiled.get_graph()
    targets = {edge.target for edge in graph_repr.edges if edge.source == "screening"}
    assert targets == {"correlation", "no_candidates"}


def test_graph_has_conditional_edge_from_rag_check():
    compiled = build_pipeline_graph(db=None)
    graph_repr = compiled.get_graph()
    targets = {edge.target for edge in graph_repr.edges if edge.source == "rag_check"}
    assert targets == {"explainer", "finalize"}


def test_no_candidates_path_goes_straight_to_end():
    compiled = build_pipeline_graph(db=None)
    graph_repr = compiled.get_graph()
    targets = {edge.target for edge in graph_repr.edges if edge.source == "no_candidates"}
    assert targets == {"__end__"}

# --- LLM provider switched off or failing ---


def test_rag_check_records_why_it_skipped_when_llm_is_off(monkeypatch):
    from agents.nodes.explainer_node import make_rag_check_node
    from config.settings import settings

    monkeypatch.setattr(settings, "llm_provider", "none")
    update = make_rag_check_node(db=None)({"log": []})
    assert update["rag_available"] is False
    assert update["skipped_steps"] == {"explainer": "LLM steps are turned off (LLM_PROVIDER=none)"}
    assert route_after_rag_check(update) == "skip_rag"


def test_explainer_stops_and_marks_skipped_when_provider_dies_mid_run(monkeypatch):
    from agents.nodes import explainer_node
    from llm import LLMUnavailable

    asked = []

    class DyingExplainer:
        def __init__(self, db):
            pass

        def index_symbol(self, symbol):
            return 1

        def explain(self, symbol, question, top_k):
            asked.append(symbol)
            raise LLMUnavailable("groq did not answer after 2 attempts (HTTP 503)")

    monkeypatch.setattr("rag.explainer.StockExplainer", DyingExplainer)
    update = explainer_node.make_explainer_node(db=None)({"shortlist": ["AAPL", "MSFT", "TCS.NS"], "log": []})
    assert asked == ["AAPL"]
    assert update["explanations"] == {}
    assert "HTTP 503" in update["skipped_steps"]["explainer"]
    assert update["errors"] == []
