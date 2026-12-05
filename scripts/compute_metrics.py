"""
CLI entry point for computing financial metrics from already-collected
line items (run scripts/collect_financials.py first).

Usage:
    python scripts/compute_metrics.py AAPL MSFT
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.session import SessionLocal  # noqa: E402
from financial_metrics.engine import MetricsEngine  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute financial metrics for given symbols.")
    parser.add_argument("symbols", nargs="+", help="Ticker symbols, e.g. AAPL MSFT")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        engine = MetricsEngine(db)
        for symbol in args.symbols:
            n = engine.compute_and_store_all(symbol)
            if n == 0:
                logger.warning("%s: 0 metrics computed — no line items found? Run collect_financials.py first", symbol)
            else:
                logger.info("%s: computed and stored %d metric values", symbol, n)
    finally:
        db.close()


if __name__ == "__main__":
    main()
