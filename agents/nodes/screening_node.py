"""
Screening node: the first real decision point in the graph. A symbol
that fails screening never reaches forecasting, risk or explanation, which
is why this is a conditional edge and not a straight line.
"""


def make_screening_node(db):
    def screening_node(state: dict) -> dict:
        from screening.criteria import default_criteria
        from screening.screener import StockScreener

        screener = StockScreener(db)
        criteria = default_criteria()
        results = [screener.evaluate(symbol, criteria) for symbol in state["universe"]]
        passed = [r for r in results if r.passed]
        screener.score_universe(passed)
        screener.store_results(results)

        shortlist = [r.symbol for r in passed]
        summary = {r.symbol: {"passed": r.passed, "score": r.score, "reasons": r.reasons} for r in results}

        log = list(state.get("log", []))
        log.append(f"screening_node: {len(shortlist)}/{len(results)} symbols passed")
        return {"shortlist": shortlist, "screening_summary": summary, "log": log}

    return screening_node


def route_after_screening(state: dict) -> str:
    """The condition: does anything remain to analyze further?"""
    return "has_candidates" if state.get("shortlist") else "no_candidates"