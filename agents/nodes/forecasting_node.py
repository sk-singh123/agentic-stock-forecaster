"""Forecasting node: backtests + forecasts every shortlisted symbol (Phase 11).

Symbol-level parallelism (config.settings.forecasting_symbol_parallelism,
default 1 = sequential) is opt-in — see that setting's docstring for the
GPU-contention tradeoff on shared hardware before raising it. When enabled,
each symbol runs in its own thread with its OWN fresh database session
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

        if settings.forecasting_symbol_parallelism <= 1:
            # Unchanged from before symbol-parallelism existed — exact same
            # code path, same shared `db` session, same sequential order.
            engine = ForecastingEngine(db)
            forecasts = {}
            for symbol in shortlist:
                suite = engine.run_default_suite(symbol, horizon)
                forecasts[symbol] = suite
                for model_name, r in suite.items():
                    if "error" in r:
                        errors.append(f"forecasting_node/{symbol}/{model_name}: {r['error']}")
        else:
            forecasts = {}

            def _run_one(symbol: str) -> tuple[str, dict]:
                from database.session import SessionLocal
                thread_db = SessionLocal()
                try:
                    return symbol, ForecastingEngine(thread_db).run_default_suite(symbol, horizon)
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
                    for model_name, r in suite.items():
                        if "error" in r:
                            errors.append(f"forecasting_node/{symbol}/{model_name}: {r['error']}")

        log = list(state.get("log", []))
        log.append(f"forecasting_node: ran model suite for {len(shortlist)} symbols")
        return {"forecasts": forecasts, "errors": errors, "log": log}

    return forecasting_node