"""
End-to-end pipeline runner: exercises every engine built in Phases 4-13
against a real symbol universe, in dependency order. Each stage is wrapped
independently so one stage's failure (e.g. Ollama not running) doesn't
block the stages that don't depend on it — you get a full pass/fail
summary at the end instead of a single stack trace.

This is the integration-level test the unit test suite can't give you:
unit tests use SQLite + fakes for LLM/vector store; this script hits your
REAL Postgres, Qdrant, and Ollama, and the REAL yfinance/SEC EDGAR APIs.

Usage:
    python scripts/run_full_pipeline.py AAPL MSFT GOOGL --start 2024-01-01 --end 2026-07-22
    python scripts/run_full_pipeline.py AAPL MSFT GOOGL --skip-rag   # if Ollama/Qdrant aren't running
    python scripts/run_full_pipeline.py --watchlist demo --start 2024-01-01 --end 2026-07-22
"""

import argparse
import logging
import sys
import time
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.watchlists import DEFAULT_WATCHLIST, WATCHLISTS, resolve_watchlist

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


class StageResult:
    def __init__(self, name: str):
        self.name = name
        self.ok = True
        self.detail = ""
        self.duration_s = 0.0


def run_stage(name: str, fn) -> StageResult:
    result = StageResult(name)
    start = time.time()
    try:
        detail = fn()
        result.detail = str(detail) if detail is not None else "ok"
    except Exception as e:  # noqa: BLE001 — a broken stage must not stop the rest of the pipeline
        result.ok = False
        result.detail = f"{type(e).__name__}: {e}"
        logger.warning("Stage '%s' failed: %s", name, result.detail)
    result.duration_s = time.time() - start
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full pipeline end-to-end for a symbol universe.")
    parser.add_argument(
        "symbols", nargs="*",
        help="Ticker symbols, e.g. AAPL MSFT GOOGL. Omit this and use --watchlist instead if you'd "
             "rather use a predefined, compute-appropriate universe.",
    )
    parser.add_argument(
        "--watchlist", choices=sorted(WATCHLISTS),
        help="Use a predefined watchlist instead of listing symbols manually. See config/watchlists.py "
             "for what each contains and why. Ignored if symbols are also given on the command line.",
    )
    parser.add_argument("--benchmark", default="SPY", help="Benchmark symbol for beta (default: SPY)")
    parser.add_argument("--start", type=parse_date, required=True)
    parser.add_argument("--end", type=parse_date, required=True)
    parser.add_argument("--horizon", type=int, default=14, help="Forecast horizon in trading days")
    parser.add_argument("--correlation-window", type=int, default=90)
    parser.add_argument("--risk-window", type=int, default=252)
    parser.add_argument("--use-sec-edgar", action="store_true", help="Also collect financials from SEC EDGAR (slower, rate-limited)")
    parser.add_argument("--skip-rag", action="store_true", help="Skip Phase 13 indexing/explanation (needs Ollama + Qdrant running)")
    args = parser.parse_args()

    if args.symbols:
        pass  # use as given
    elif args.watchlist:
        args.symbols = resolve_watchlist(args.watchlist)
    else:
        args.symbols = resolve_watchlist(DEFAULT_WATCHLIST)
        logger.info("No symbols or --watchlist given — defaulting to watchlist '%s': %s", DEFAULT_WATCHLIST, args.symbols)

    all_symbols = list(dict.fromkeys([*args.symbols, args.benchmark]))  # de-duped, benchmark included
    results: list[StageResult] = []

    # --- Stage 0: schema ---
    def _init_db():
        from database import models  # noqa: F401 — import registers every table on Base.metadata
        from database.session import Base, engine
        Base.metadata.create_all(bind=engine)
        return f"{len(Base.metadata.tables)} tables verified"

    results.append(run_stage("init_db", _init_db))
    if not results[-1].ok:
        _print_summary(results)
        sys.exit(1)  # nothing downstream can work without a schema

    from database.session import SessionLocal

    db = SessionLocal()
    try:
        # --- Stage 1: prices (every symbol including the benchmark) ---
        def _collect_prices():
            from data_collection.sources.yfinance_source import YFinanceCollector
            collector = YFinanceCollector()
            total = 0
            for symbol in all_symbols:
                total += collector.collect_and_store(symbol, args.start, args.end, db)
            return f"{total} price rows across {len(all_symbols)} symbols"

        results.append(run_stage("collect_prices", _collect_prices))

        # --- Stage 2: financial statements (target symbols only, not the benchmark index) ---
        def _collect_financials():
            from data_collection.sources.yfinance_financials_source import YFinanceFinancialsCollector
            collector = YFinanceFinancialsCollector()
            total = 0
            for symbol in args.symbols:
                total += collector.collect_and_store(symbol, db)
            if args.use_sec_edgar:
                from data_collection.sources.sec_edgar_source import SECEdgarCollector
                sec_collector = SECEdgarCollector()
                for symbol in args.symbols:
                    total += sec_collector.collect_and_store(symbol, db)
            return f"{total} line items across {len(args.symbols)} symbols"

        results.append(run_stage("collect_financials", _collect_financials))

        # --- Stage 3: financial metrics ---
        def _compute_metrics():
            from financial_metrics.engine import MetricsEngine
            engine = MetricsEngine(db)
            total = sum(engine.compute_and_store_all(s) for s in args.symbols)
            return f"{total} metric values"

        results.append(run_stage("compute_metrics", _compute_metrics))

        # --- Stage 4: technical indicators (every symbol including benchmark, for beta later) ---
        def _compute_indicators():
            from technical_indicators.engine import IndicatorEngine
            engine = IndicatorEngine(db)
            total = sum(engine.compute_and_store(s) for s in all_symbols)
            return f"{total} indicator values"

        results.append(run_stage("compute_indicators", _compute_indicators))

        # --- Stage 5: screening ---
        def _run_screening():
            from screening.criteria import default_criteria
            from screening.screener import StockScreener
            screener = StockScreener(db)
            criteria = default_criteria()
            screening_results = [screener.evaluate(s, criteria) for s in args.symbols]
            passed = [r for r in screening_results if r.passed]
            screener.score_universe(passed)
            screener.store_results(screening_results)
            return f"{len(passed)}/{len(screening_results)} symbols passed"

        results.append(run_stage("run_screening", _run_screening))

        # --- Stage 6: correlations ---
        def _compute_correlations():
            from correlation.engine import CorrelationEngine
            engine = CorrelationEngine(db, window_days=args.correlation_window)
            n = engine.compute_and_store(args.symbols)
            return f"{n} pairs (window={args.correlation_window}d)"

        results.append(run_stage("compute_correlations", _compute_correlations))

        # --- Stage 7: graph ---
        def _build_graph():
            from graph.builder import GraphBuilder
            builder = GraphBuilder(db, correlation_window_days=args.correlation_window)
            snapshot = builder.build_graph(args.symbols)
            return f"{len(snapshot.symbols)} nodes, {len(snapshot.edge_index) // 2} edges"

        results.append(run_stage("build_graph", _build_graph))

        # --- Stage 8: forecasting ---
        def _run_forecasting():
            from forecasting.engine import ForecastingEngine
            engine = ForecastingEngine(db)
            total_forecasted = 0
            failures = []
            for symbol in args.symbols:
                suite = engine.run_default_suite(symbol, args.horizon)
                for model_name, r in suite.items():
                    if "error" in r:
                        failures.append(f"{symbol}/{model_name}")
                    else:
                        total_forecasted += r.get("n_forecasted", 0)
            note = f", {len(failures)} model failures" if failures else ""
            return f"{total_forecasted} forecast rows{note}"

        results.append(run_stage("run_forecasting", _run_forecasting))

        # --- Stage 9: risk ---
        def _compute_risk():
            from risk.engine import RiskEngine
            engine = RiskEngine(db, window_days=args.risk_window, benchmark_symbol=args.benchmark)
            total = sum(engine.compute_and_store(s) for s in args.symbols)
            concentration = engine.compute_portfolio_concentration(args.symbols, correlation_window_days=args.correlation_window)
            conc_str = f", concentration={concentration:.3f}" if concentration is not None else ""
            return f"{total} risk metric values{conc_str}"

        results.append(run_stage("compute_risk", _compute_risk))

        # --- Stage 10: RAG indexing + one sample explanation ---
        if not args.skip_rag:
            def _rag_index_and_explain():
                from rag.explainer import StockExplainer
                explainer = StockExplainer(db)
                total_indexed = sum(explainer.index_symbol(s) for s in args.symbols)
                sample_symbol = args.symbols[0]
                answer = explainer.explain(sample_symbol, "Is this stock financially healthy?")
                return f"{total_indexed} facts indexed; sample explanation for {sample_symbol}: {answer[:80]}..."

            results.append(run_stage("rag_index_and_explain", _rag_index_and_explain))
        else:
            skipped = StageResult("rag_index_and_explain")
            skipped.detail = "skipped (--skip-rag)"
            results.append(skipped)

    finally:
        db.close()

    _print_summary(results)
    if any(not r.ok for r in results):
        sys.exit(1)


def _print_summary(results: list[StageResult]) -> None:
    print("\n" + "=" * 70)
    print("PIPELINE SUMMARY")
    print("=" * 70)
    for r in results:
        status = "PASS" if r.ok else "FAIL"
        print(f"[{status}] {r.name:<28} ({r.duration_s:5.1f}s)  {r.detail}")
    print("=" * 70)
    n_ok = sum(1 for r in results if r.ok)
    print(f"{n_ok}/{len(results)} stages succeeded")


if __name__ == "__main__":
    main()