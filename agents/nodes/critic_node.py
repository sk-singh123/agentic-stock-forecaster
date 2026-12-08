"""
Critic node: challenges every shortlisted symbol's data against concrete,
already-computed evidence (see critic/engine.py for exactly how and why
this is deliberately rule-based, not another LLM call).

Placement matters: this runs AFTER risk (so risk metrics are available to
challenge) but BEFORE the rag_check/explainer branch — and unlike the
explainer, this node has NO dependency on Ollama/Qdrant being reachable.
A critique is produced whether or not RAG is available, which is a real,
structural advantage of the rule-based design: the pipeline's most
skeptical check is also its most reliable one.
"""


def make_critic_node(db):
    def critic_node(state: dict) -> dict:
        from critic.engine import CriticEngine
        from risk.portfolio_risk import portfolio_objections

        engine = CriticEngine(db)
        critiques = {}
        for symbol in state["shortlist"]:
            critiques[symbol] = engine.challenge(symbol)

        portfolio_notes = portfolio_objections(state.get("portfolio_risk") or {})

        low_confidence = [s for s, c in critiques.items() if c["confidence_level"] == "low"]

        log = list(state.get("log", []))
        log.append(
            f"critic_node: challenged {len(critiques)} symbol(s)"
            + (f" — LOW CONFIDENCE: {low_confidence}" if low_confidence else " — no low-confidence flags")
        )
        if portfolio_notes:
            log.append("critic_node: portfolio — " + "; ".join(o["evidence"] for o in portfolio_notes))
        return {"critiques": critiques, "portfolio_critique": portfolio_notes, "log": log}

    return critic_node