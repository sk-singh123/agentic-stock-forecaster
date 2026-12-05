"""Correlation node: pairwise correlations, computed only for symbols that survived screening."""


def make_correlation_node(db):
    def correlation_node(state: dict) -> dict:
        from correlation.engine import CorrelationEngine

        engine = CorrelationEngine(db, window_days=state.get("correlation_window", 90))
        n = engine.compute_and_store(state["shortlist"])

        log = list(state.get("log", []))
        log.append(f"correlation_node: {n} pairs computed for {len(state['shortlist'])} shortlisted symbols")
        return {"correlation_pairs": n, "log": log}

    return correlation_node