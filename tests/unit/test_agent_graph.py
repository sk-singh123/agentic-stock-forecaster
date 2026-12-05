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