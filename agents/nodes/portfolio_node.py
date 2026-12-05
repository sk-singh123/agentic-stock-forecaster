"""
Portfolio node: turns the shortlist into a capped allocation.

The result is always a draft. It becomes "recommended" only after a person
approves it through the API (POST /v1/runs/{id}/approve); the graph itself
never marks a portfolio as recommended.
"""


def make_portfolio_node(db):
    def portfolio_node(state: dict) -> dict:
        import pandas as pd

        from database.queries import get_price_series
        from portfolio.constrained import allocate

        log = list(state.get("log", []))
        shortlist = state.get("shortlist", [])
        cap = state.get("max_weight", 0.30)
        if len(shortlist) * cap < 1 - 1e-9:
            message = (f"{len(shortlist)} stocks with a {cap:.0%} cap can't add up to 100%; "
                       f"widen the universe or raise the cap.")
            log.append(f"portfolio_node: {message}")
            return {"portfolio": {"status": "not_built", "reason": message}, "log": log}
        prices = pd.DataFrame({s: get_price_series(db, s) for s in shortlist}).dropna()
        window = prices.iloc[-state.get("risk_window", 252):]
        returns = window.pct_change().dropna()
        weights, warning = allocate(returns, cap, state.get("risk_preference", "Balanced"))
        portfolio = {"status": "draft_awaiting_approval", "method": "min-variance blend, capped",
                     "max_weight": cap, "weights": {s: round(float(w), 4) for s, w in weights.items()},
                     "covariance_window_days": len(returns), "warning": warning}
        log.append(f"portfolio_node: draft weights for {len(weights)} stocks, max {weights.max():.2%}")
        return {"portfolio": portfolio, "log": log}

    return portfolio_node
