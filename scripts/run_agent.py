"""
CLI entry point for the agentic pipeline — the LangGraph-orchestrated
version of scripts/run_full_pipeline.py, with real conditional branching
instead of a fixed linear sequence.

Usage:
    python scripts/run_agent.py AAPL MSFT GOOGL --start 2024-01-01 --end 2026-07-22
    python scripts/run_agent.py AAPL MSFT GOOGL --start 2024-01-01 --end 2026-07-22 --skip-rag
    python scripts/run_agent.py --watchlist demo --start 2024-01-01 --end 2026-07-22
"""

import argparse
import logging
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.watchlists import DEFAULT_WATCHLIST, WATCHLISTS, resolve_watchlist

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LangGraph-orchestrated agentic pipeline.")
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
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--start", type=parse_date, required=True)
    parser.add_argument("--end", type=parse_date, required=True)
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--correlation-window", type=int, default=90)
    parser.add_argument("--risk-window", type=int, default=252)
    parser.add_argument("--correlation-threshold", type=float, default=0.5)
    parser.add_argument("--question", default=None)
    parser.add_argument("--skip-rag", action="store_true")
    args = parser.parse_args()

    if args.symbols:
        symbols = args.symbols
    elif args.watchlist:
        symbols = resolve_watchlist(args.watchlist)
    else:
        symbols = resolve_watchlist(DEFAULT_WATCHLIST)
        logger.info("No symbols or --watchlist given — defaulting to watchlist '%s': %s", DEFAULT_WATCHLIST, symbols)

    from database import models  # noqa: F401 — registers every table on Base.metadata
    from database.session import Base, SessionLocal, engine

    Base.metadata.create_all(bind=engine)

    from agents.graph import build_pipeline_graph

    db = SessionLocal()
    try:
        compiled_graph = build_pipeline_graph(db)
        initial_state = {
            "universe": symbols,
            "benchmark": args.benchmark,
            "start_date": args.start,
            "end_date": args.end,
            "horizon": args.horizon,
            "correlation_window": args.correlation_window,
            "risk_window": args.risk_window,
            "correlation_threshold": args.correlation_threshold,
            "question": args.question,
            "skip_rag": args.skip_rag,
            "log": [],
            "errors": [],
        }
        final_state = compiled_graph.invoke(initial_state)
    finally:
        db.close()

    print("\n" + "=" * 70)
    print("AGENT RUN LOG")
    print("=" * 70)
    for line in final_state.get("log", []):
        print(f"  {line}")

    if final_state.get("errors"):
        print("\nERRORS:")
        for err in final_state["errors"]:
            print(f"  - {err}")

    if final_state.get("shortlist"):
        print(f"\nShortlist: {final_state['shortlist']}")
        if final_state.get("risk_summary", {}).get("portfolio_concentration") is not None:
            print(f"Portfolio concentration: {final_state['risk_summary']['portfolio_concentration']:.3f}")

        for symbol, critique in final_state.get("critiques", {}).items():
            level = critique["confidence_level"]
            marker = {"high": "", "medium": " [MEDIUM CONFIDENCE]", "low": " [LOW CONFIDENCE]"}[level]
            print(f"\n--- {symbol} critic assessment ---{marker}")
            if not critique["objections"]:
                print("  No objections raised against the available data.")
            else:
                for obj in critique["objections"]:
                    print(f"  [{obj['severity'].upper()}] {obj['criterion']}: {obj['evidence']}")

        for symbol, explanation in final_state.get("explanations", {}).items():
            print(f"\n--- {symbol} explanation ---\n{explanation}")
    else:
        print("\nNo symbols passed screening — nothing further was computed.")
    print("=" * 70)


if __name__ == "__main__":
    main()