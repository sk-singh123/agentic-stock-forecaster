"""
RAG check + explainer nodes: the second conditional branch point.
Ollama/Qdrant are external services that may not be running — rather than
letting a connection failure crash the whole graph, we probe reachability
first and route around explanation entirely if unavailable, still
finalizing the report with everything computed so far.
"""


def make_rag_check_node(db):
    def rag_check_node(state: dict) -> dict:
        available = True
        if state.get("skip_rag"):
            available = False
        else:
            try:
                from rag.vector_store import QdrantStore

                store = QdrantStore()
                store.client.get_collections()  # cheap reachability probe, no data touched
            except Exception:  # noqa: BLE001 — any failure here just means "unavailable"
                available = False

        log = list(state.get("log", []))
        log.append(f"rag_check_node: rag_available={available}")
        return {"rag_available": available, "log": log}

    return rag_check_node


def route_after_rag_check(state: dict) -> str:
    return "run_rag" if state.get("rag_available") else "skip_rag"


def make_explainer_node(db):
    def explainer_node(state: dict) -> dict:
        from rag.explainer import StockExplainer

        explainer = StockExplainer(db)
        question = state.get("question") or "Is this stock financially healthy and how might it perform?"
        explanations = {}
        errors = list(state.get("errors", []))

        for symbol in state["shortlist"]:
            try:
                explainer.index_symbol(symbol)
                explanations[symbol] = explainer.explain(symbol, question, top_k=15)
            except Exception as e:  # noqa: BLE001 — one symbol's explanation failure shouldn't halt the graph
                errors.append(f"explainer_node/{symbol}: {e}")

        log = list(state.get("log", []))
        log.append(f"explainer_node: explained {len(explanations)}/{len(state['shortlist'])} symbols")
        return {"explanations": explanations, "errors": errors, "log": log}

    return explainer_node