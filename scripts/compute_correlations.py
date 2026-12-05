"""
CLI entry point for pairwise correlation analysis (run collect_prices.py first).

Usage:
    python scripts/compute_correlations.py AAPL MSFT GOOGL AMZN --window 90
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from correlation.engine import CorrelationEngine  # noqa: E402
from database.session import SessionLocal  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute pairwise return correlations for a symbol universe.")
    parser.add_argument("symbols", nargs="+", help="Ticker symbols, e.g. AAPL MSFT GOOGL AMZN")
    parser.add_argument("--window", type=int, default=90, help="Trailing trading days to use (default: 90)")
    parser.add_argument("--min-overlap", type=int, default=30, help="Minimum overlapping observations required (default: 30)")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        engine = CorrelationEngine(db, window_days=args.window, min_overlap=args.min_overlap)
        n = engine.compute_and_store(args.symbols)
        if n == 0:
            logger.warning("0 correlation pairs computed — check price data exists for these symbols and overlaps sufficiently")
        else:
            logger.info("Computed and stored %d correlation pairs (window=%dd)", n, args.window)
    finally:
        db.close()


if __name__ == "__main__":
    main()