"""Graph node: builds the stock relationship graph for the shortlist (Phase 10)."""


def make_graph_node(db):
    def graph_node(state: dict) -> dict:
        from graph.builder import GraphBuilder

        builder = GraphBuilder(
            db,
            correlation_threshold=state.get("correlation_threshold", 0.5),
            correlation_window_days=state.get("correlation_window", 90),
        )
        snapshot = builder.build_graph(state["shortlist"])
        n_edges = len(snapshot.edge_index) // 2

        log = list(state.get("log", []))
        log.append(f"graph_node: {len(snapshot.symbols)} nodes, {n_edges} edges")
        return {"graph_summary": {"n_nodes": len(snapshot.symbols), "n_edges": n_edges}, "log": log}

    return graph_node