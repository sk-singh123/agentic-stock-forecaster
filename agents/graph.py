"""
Assembles the full pipeline as a LangGraph StateGraph.

Two genuine conditional branches:
  1. After screening: symbols that all failed -> "no_candidates" (early exit,
     nothing downstream computed) vs. at least one passed -> continue the
     full analysis pipeline.
  2. After the RAG availability check: Ollama/Qdrant unreachable ->
     "finalize" directly (skip explanation, keep everything else) vs.
     available -> run the explainer.

The portfolio node builds a capped draft allocation that only becomes
"recommended" after human approval through the API. It runs before risk, which
measures that draft's VaR, and the critic, which challenges it.

The critic node sits between risk and rag_check, unconditionally — it has
no LLM/Qdrant dependency (see critic/engine.py), so it always runs and
always produces a confidence assessment, even on the "skip_rag" path where
the explainer itself doesn't run. That's a deliberate ordering choice: the
pipeline's most skeptical check is also its most reliable one.

Every node function is created via a `make_*_node(db)` factory — this is
dependency injection for LangGraph nodes, which otherwise only receive
`state`, not arbitrary constructor arguments.
"""

from langgraph.graph import END, START, StateGraph

from agents.nodes.correlation_node import make_correlation_node
from agents.nodes.critic_node import make_critic_node
from agents.nodes.data_node import make_data_node
from agents.nodes.explainer_node import make_explainer_node, make_rag_check_node, route_after_rag_check
from agents.nodes.finalize_node import finalize_node, no_candidates_node
from agents.nodes.forecasting_node import make_forecasting_node
from agents.nodes.graph_node import make_graph_node
from agents.nodes.portfolio_node import make_portfolio_node
from agents.nodes.risk_node import make_risk_node
from agents.nodes.screening_node import make_screening_node, route_after_screening
from agents.state import PipelineState


def build_pipeline_graph(db, wrap=None):
    """`wrap(name, fn)` lets agents/runtime.py add tracing, retries and timeouts to every node."""
    g = StateGraph(PipelineState)
    if wrap is not None:
        add_node = g.add_node
        g.add_node = lambda name, fn: add_node(name, wrap(name, fn))  # type: ignore[method-assign]

    g.add_node("data", make_data_node(db))
    g.add_node("screening", make_screening_node(db))
    g.add_node("no_candidates", no_candidates_node)
    g.add_node("correlation", make_correlation_node(db))
    g.add_node("graph_build", make_graph_node(db))
    g.add_node("forecasting", make_forecasting_node(db))
    g.add_node("risk", make_risk_node(db))
    g.add_node("critic", make_critic_node(db))
    g.add_node("portfolio", make_portfolio_node(db))
    g.add_node("rag_check", make_rag_check_node(db))
    g.add_node("explainer", make_explainer_node(db))
    g.add_node("finalize", finalize_node)

    g.add_edge(START, "data")
    g.add_edge("data", "screening")
    g.add_conditional_edges(
        "screening", route_after_screening, {"has_candidates": "correlation", "no_candidates": "no_candidates"}
    )
    g.add_edge("no_candidates", END)
    g.add_edge("correlation", "graph_build")
    g.add_edge("graph_build", "forecasting")
    g.add_edge("forecasting", "portfolio")
    g.add_edge("portfolio", "risk")
    g.add_edge("risk", "critic")
    g.add_edge("critic", "rag_check")
    g.add_conditional_edges("rag_check", route_after_rag_check, {"run_rag": "explainer", "skip_rag": "finalize"})
    g.add_edge("explainer", "finalize")
    g.add_edge("finalize", END)

    return g.compile()