"""
Shared state flowing through every node in the pipeline graph. LangGraph
merges each node's returned dict into this state automatically — nodes
only need to return the keys they actually changed.
"""

from datetime import date
from typing import TypedDict


class PipelineState(TypedDict, total=False):
    # --- input ---
    universe: list[str]
    benchmark: str
    start_date: date
    end_date: date
    horizon: int
    correlation_window: int
    risk_window: int
    correlation_threshold: float
    question: str
    skip_rag: bool
    max_weight: float                    # per-stock cap for the draft portfolio (default 0.30)
    risk_preference: str                 # Conservative | Balanced | Growth

    # --- populated as the graph runs ---
    shortlist: list[str]                 # symbols that passed screening
    screening_summary: dict              # {symbol: {passed, score, reasons}}
    correlation_pairs: int
    graph_summary: dict                  # {n_nodes, n_edges}
    forecasts: dict                      # {symbol: {model_name: {...}}}
    selected_models: dict                # {symbol: {target group: model name}}, chosen on held-out data
    portfolio_risk: dict                 # VaR, ES, traffic light, breach probability for the draft portfolio
    portfolio_critique: list             # critic objections about the portfolio as a whole
    risk_summary: dict                   # {symbol: {...}}, plus "portfolio_concentration"
    critiques: dict                      # {symbol: {objections, confidence_level, ...}} — see critic/engine.py
    explanations: dict                   # {symbol: str}
    rag_available: bool
    portfolio: dict                      # draft weights; 'recommended' only after human approval
    skipped_steps: dict                  # {step: plain-language reason}, e.g. LLM off or provider down

    # --- diagnostics ---
    log: list[str]
    errors: list[str]