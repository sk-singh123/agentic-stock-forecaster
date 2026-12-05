"""
CLI entry point for stock screening. Run collect_prices.py, collect_financials.py,
compute_metrics.py, and compute_indicators.py first for each symbol.

Usage:
    python scripts/run_screening.py AAPL MSFT GOOGL AMZN
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.session import SessionLocal  # noqa: E402
from screening.criteria import default_criteria  # noqa: E402
from screening.screener import StockScreener  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen and rank a universe of stocks.")
    parser.add_argument("symbols", nargs="+", help="Ticker symbols to screen, e.g. AAPL MSFT GOOGL")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        screener = StockScreener(db)
        criteria = default_criteria()

        results = [screener.evaluate(symbol, criteria) for symbol in args.symbols]
        passed = [r for r in results if r.passed]
        screener.score_universe(passed)  # scores only the shortlist, relative to each other
        run_id = screener.store_results(results)

        print(f"\nScreening run {run_id}")
        print(f"{'Symbol':<8}{'Passed':<8}{'Score':<8}{'Completeness':<14}Reasons")
        for r in sorted(results, key=lambda r: (not r.passed, -(r.score or 0))):
            score_str = f"{r.score:.4f}" if r.score is not None else "-"
            print(f"{r.symbol:<8}{str(r.passed):<8}{score_str:<8}{r.data_completeness:<14.0%}{'; '.join(r.reasons)}")
    finally:
        db.close()


if __name__ == "__main__":
    main()