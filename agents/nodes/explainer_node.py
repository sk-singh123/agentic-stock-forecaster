"""
RAG check + explainer nodes: the second conditional branch point.

The LLM provider and the vector store may be off or unreachable. Instead of
letting that crash the graph, the check node decides up front, records why in
`skipped_steps`, and the graph finalises with everything computed so far.
"""


def make_rag_check_node(db):
    def rag_check_node(state: dict) -> dict:
        from llm import LLMUnavailable, active_provider

        reason = None
        if state.get("skip_rag"):
            reason = "explanation not requested for this run"
        else:
            try:
                if active_provider() == "none":
                    reason = "LLM steps are turned off (LLM_PROVIDER=none)"
            except LLMUnavailable as exc:
                reason = str(exc)
        if reason is None:
            try:
                from rag.vector_store import QdrantStore

                QdrantStore().client.get_collections()  # cheap reachability probe, no data touched
            except Exception as exc:  # noqa: BLE001 - any failure here just means "unavailable"
                reason = f"vector store unreachable ({type(exc).__name__})"

        log = list(state.get("log", []))
        log.append(f"rag_check_node: rag_available={reason is None}" + (f" ({reason})" if reason else ""))
        update = {"rag_available": reason is None, "log": log}
        if reason:
            update["skipped_steps"] = {**state.get("skipped_steps", {}), "explainer": reason}
        return update

    return rag_check_node


def route_after_rag_check(state: dict) -> str:
    return "run_rag" if state.get("rag_available") else "skip_rag"


def make_explainer_node(db):
    def explainer_node(state: dict) -> dict:
        from rag.explainer import StockExplainer

        from llm import LLMUnavailable

        explainer = StockExplainer(db)
        question = state.get("question") or "Is this stock financially healthy and how might it perform?"
        explanations = {}
        errors = list(state.get("errors", []))
        skipped = dict(state.get("skipped_steps", {}))

        for symbol in state["shortlist"]:
            try:
                explainer.index_symbol(symbol)
                explanations[symbol] = explainer.explain(symbol, question, top_k=15)
            except LLMUnavailable as exc:
                # Same cause for every remaining symbol, so stop asking.
                skipped["explainer"] = f"LLM failed mid-run: {exc}"
                break
            except Exception as e:  # noqa: BLE001 - one symbol's explanation failure shouldn't halt the graph
                errors.append(f"explainer_node/{symbol}: {e}")

        log = list(state.get("log", []))
        log.append(f"explainer_node: explained {len(explanations)}/{len(state['shortlist'])} symbols")
        return {"explanations": explanations, "errors": errors, "log": log, "skipped_steps": skipped}

    return explainer_node