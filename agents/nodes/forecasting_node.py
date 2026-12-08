"""Forecasting node: backtests + forecasts every shortlisted symbol, and picks one model per target group.

A model that can't run here (light mode, no PyTorch, too few stocks) goes in `skipped_steps`, not `errors`.
If every return model but naive fails for a stock, naive is used and that's reported as a skipped step too.

Symbol-level parallelism (config.settings.forecasting_symbol_parallelism,
default 1 = sequential) is opt-in. When enabled, each symbol runs in its own thread with its OWN fresh database session
(SessionLocal() per thread, not the shared `db` passed into this node) —
SQLAlchemy sessions are not thread-safe for concurrent use, the same reason
ForecastingEngine's own model-level parallelism already writes sequentially
after a concurrent compute phase (see forecasting/engine.py's docstring).
Each symbol's own suite already commits its own results before that
symbol's thread finishes, so later nodes reading via the shared `db`
session see them via a fresh query (standard READ COMMITTED behavior),
not via this node's own session object.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed


def make_forecasting_node(db):
    def forecasting_node(state: dict) -> dict:
        from config.settings import settings
        from forecasting.engine import ForecastingEngine

        horizon = state.get("horizon", 14)
        shortlist = state["shortlist"]
        errors = list(state.get("errors", []))
        skipped = dict(state.get("skipped_steps", {}))

        if settings.forecasting_symbol_parallelism <= 1:
            # Unchanged from before symbol-parallelism existed — exact same
            # code path, same shared `db` session, same sequential order.
            engine = ForecastingEngine(db)
            engine.load_panel(shortlist)
            forecasts = {}
            for symbol in shortlist:
                suite = engine.run_default_suite(symbol, horizon)
                forecasts[symbol] = suite
                _collect_errors(symbol, suite, errors, skipped)
        else:
            forecasts = {}

            def _run_one(symbol: str) -> tuple[str, dict]:
                from database.session import SessionLocal
                thread_db = SessionLocal()
                try:
                    engine = ForecastingEngine(thread_db)
                    engine.load_panel(shortlist)
                    return symbol, engine.run_default_suite(symbol, horizon)
                finally:
                    thread_db.close()

            with ThreadPoolExecutor(max_workers=settings.forecasting_symbol_parallelism) as pool:
                futures = {pool.submit(_run_one, symbol): symbol for symbol in shortlist}
                for future in as_completed(futures):
                    symbol = futures[future]
                    try:
                        _, suite = future.result()
                    except Exception as exc:  # a whole symbol's suite failing must not crash the others
                        errors.append(f"forecasting_node/{symbol}: {exc}")
                        continue
                    forecasts[symbol] = suite
                    _collect_errors(symbol, suite, errors, skipped)

        selected = {symbol: _select(symbol, suite, skipped) for symbol, suite in forecasts.items()}
        log = list(state.get("log", []))
        log.append(f"forecasting_node: ran model suite for {len(shortlist)} symbols")
        return {"forecasts": forecasts, "selected_models": selected, "errors": errors, "skipped_steps": skipped, "log": log}

    return forecasting_node


def _collect_errors(symbol, suite, errors, skipped):
    for model_name, r in suite.items():
        if "skipped" in r:
            skipped[model_name] = r["skipped"]
        elif "error" in r:
            errors.append(f"forecasting_node/{symbol}/{model_name}: {r['error']}")


def _select(symbol, suite, skipped):
    """Best model per target group on held-out data; naive when no return model produced a score."""
    from forecasting import registry
    from forecasting.engine import best_models

    best = best_models(suite)
    others = [r for name, r in suite.items() if name in registry.all_models()
              and name != "naive" and registry.target_of(name) == "return"]
    if best["return"] is None:
        best["return"] = "naive"
    if any("error" in r for r in others) and all("error" in r or "skipped" in r for r in others):
        skipped[f"forecast_model/{symbol}"] = "every return model failed to fit; using naive (no change)"
    return best
