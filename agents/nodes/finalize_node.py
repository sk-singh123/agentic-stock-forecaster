"""Terminal nodes: no_candidates (early-exit path) and finalize (normal end of graph)."""


def no_candidates_node(state: dict) -> dict:
    log = list(state.get("log", []))
    log.append("no_candidates_node: no symbols passed screening — pipeline ends early, nothing further to compute")
    return {"log": log}


def finalize_node(state: dict) -> dict:
    log = list(state.get("log", []))
    log.append("finalize_node: pipeline complete")
    return {"log": log}