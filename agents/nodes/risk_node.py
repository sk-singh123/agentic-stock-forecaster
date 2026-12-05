"""Risk node: per-symbol risk metrics plus portfolio concentration across the shortlist (Phase 12)."""


def make_risk_node(db):
    def risk_node(state: dict) -> dict:
        from risk.engine import RiskEngine

        engine = RiskEngine(
            db, window_days=state.get("risk_window", 252), benchmark_symbol=state.get("benchmark", "SPY")
        )
        risk_summary: dict = {}
        for symbol in state["shortlist"]:
            n = engine.compute_and_store(symbol)
            risk_summary[symbol] = engine.compute_for_symbol(symbol) if n else {}

        concentration = engine.compute_portfolio_concentration(
            state["shortlist"], correlation_window_days=state.get("correlation_window", 90)
        )
        risk_summary["portfolio_concentration"] = concentration

        log = list(state.get("log", []))
        log.append(f"risk_node: computed risk metrics for {len(state['shortlist'])} symbols")
        return {"risk_summary": risk_summary, "log": log}

    return risk_node