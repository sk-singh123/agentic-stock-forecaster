"""One selected-stock scope through LangGraph, with per-source failure isolation."""
from typing import TypedDict
import pandas as pd
from analysis.context import AnalysisContext
from analysis.analytics import technical, correlation, risk_analysis
from analysis.fundamentals import fetch_fundamentals
from critic.scoped import assess


class State(TypedDict, total=False):
    context: AnalysisContext
    frames: dict
    benchmark_prices: object
    errors: dict


def adjusted_frame(frame):
    frame = frame.copy()
    ratio = frame.adj_close/frame.close
    for key in ("open", "high", "low", "close"):
        frame[key] = frame[key] * ratio
    return frame


def analyze(context, frames, benchmark_prices=None, financial_provider=fetch_fundamentals):
    from langgraph.graph import StateGraph, START, END
    if set(frames) != set(context.symbols):
        raise ValueError("Pipeline frames must exactly match selected constituents")
    def calculate(state):
        ctx, errors = state["context"], {}
        fundamentals, technicals = {}, {}
        for symbol in ctx.symbols:
            try:
                fundamentals[symbol] = financial_provider(symbol, (ctx.get("selection"))["sectors"][symbol])
            except Exception as exc:
                fundamentals[symbol] = {"company": symbol, "rows": [], "health": "Financial health cannot be assessed: financials unavailable."}
                errors[f"fundamentals/{symbol}"] = type(exc).__name__
            try:
                technicals[symbol] = technical(adjusted_frame(frames[symbol]))
            except Exception as exc:
                errors[f"technicals/{symbol}"] = type(exc).__name__
        ctx.put("fundamentals", fundamentals, ctx.run_id, ctx.symbols)
        ctx.put("technicals", technicals, ctx.run_id, ctx.symbols)
        prices = pd.DataFrame({s: frames[s].adj_close for s in ctx.symbols})
        matrix, counts = correlation(prices)
        ctx.put("correlation", {"matrix": matrix.where(matrix.notna(), None).astype(object).where(matrix.notna(), None).to_dict(), "counts": counts.to_dict()}, ctx.run_id, ctx.symbols)
        try:
            ctx.put("risk", risk_analysis(prices, ctx.allocations, benchmark_prices, ctx.horizon), ctx.run_id, ctx.symbols)
        except Exception as exc:
            errors["risk"] = type(exc).__name__
        return {"context": ctx, "errors": errors}
    def criticize(state):
        ctx = state["context"]
        ctx.put("critics", assess(ctx), ctx.run_id, ctx.symbols)
        return {"context": ctx}
    graph = StateGraph(State)
    graph.add_node("selected_analysis", calculate)
    graph.add_node("critics", criticize)
    graph.add_edge(START, "selected_analysis")
    graph.add_edge("selected_analysis", "critics")
    graph.add_edge("critics", END)
    return graph.compile().invoke({"context": context, "frames": frames, "benchmark_prices": benchmark_prices})
