"""Risk node: per-symbol risk metrics, concentration across the shortlist, and VaR for the draft portfolio.

The portfolio report (risk/portfolio_risk.py) is optional: if it or its breach model can't run, that's a
skipped step with a reason and the rest of the run carries on.
"""


def make_risk_node(db):
    def risk_node(state: dict) -> dict:
        from risk.engine import RiskEngine

        engine = RiskEngine(
            db, window_days=state.get("risk_window", 252), benchmark_symbol=state.get("benchmark", "SPY")
        )
        risk_summary: dict = {}
        for symbol in state["shortlist"]:
            n = engine.compute_and_store(symbol)
            risk_summary[symbol] = engine.compute_for_symbol(symbol) if n else {}

        concentration = engine.compute_portfolio_concentration(
            state["shortlist"], correlation_window_days=state.get("correlation_window", 90)
        )
        risk_summary["portfolio_concentration"] = concentration

        skipped = dict(state.get("skipped_steps", {}))
        report = _portfolio_report(db, state, skipped)

        log = list(state.get("log", []))
        log.append(f"risk_node: computed risk metrics for {len(state['shortlist'])} symbols")
        if report["status"] == "ok":
            log.append(f"risk_node: portfolio 1-day 99% VaR {report['headline']['var']:.2%}, "
                       f"traffic light {report['traffic_light']['colour']}")
        return {"risk_summary": risk_summary, "portfolio_risk": report, "skipped_steps": skipped, "log": log}

    return risk_node


def _portfolio_report(db, state, skipped) -> dict:
    import pandas as pd

    from database.queries import get_price_series
    from risk.portfolio_risk import portfolio_risk_report

    weights = (state.get("portfolio") or {}).get("weights")
    if not weights:
        reason = "no draft portfolio to measure"
    else:
        try:
            prices = pd.DataFrame({s: get_price_series(db, s) for s in weights})
            benchmark = get_price_series(db, state.get("benchmark", "SPY"))
            benchmark.index = pd.to_datetime(benchmark.index)
            report = portfolio_risk_report(prices, weights, _volumes(db, list(weights)),
                                           benchmark if len(benchmark) else None, _macro(db))
            if report["breach_model"]["status"] == "skipped":
                skipped["breach_model"] = report["breach_model"]["reason"]
            return report
        except ValueError as exc:
            reason = str(exc)
        except Exception as exc:  # noqa: BLE001 - an extra report must not sink the run
            reason = f"{type(exc).__name__}: {exc}"[:200]
    skipped["portfolio_risk"] = reason
    return {"status": "skipped", "reason": reason}


def _volumes(db, symbols):
    import pandas as pd

    from database.queries import get_reconciled_price_rows
    frame = pd.DataFrame({s: pd.Series({d: row.volume for d, row in get_reconciled_price_rows(db, s).items()}, dtype=float)
                          for s in symbols})
    frame.index = pd.to_datetime(frame.index)
    return frame


def _macro(db):
    """Macro series from the bundled snapshot in demo mode, otherwise whichever are in the database."""
    import pandas as pd

    from config.settings import settings
    from database.queries import get_price_series
    from risk.features import MACRO_SERIES, macro_from_snapshot
    if settings.demo_mode:
        return macro_from_snapshot()
    out = {}
    for name, ticker in MACRO_SERIES.items():
        series = get_price_series(db, ticker)
        if len(series):
            series.index = pd.to_datetime(series.index)
            out[name] = series
    return out
