"""
CLI entry point for computing technical indicators from stored price data
(run scripts/collect_prices.py first).

Usage:
    python scripts/compute_indicators.py AAPL MSFT
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.session import SessionLocal  # noqa: E402
from technical_indicators.engine import IndicatorEngine  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute technical indicators for given symbols.")
    parser.add_argument("symbols", nargs="+", help="Ticker symbols, e.g. AAPL MSFT")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        engine = IndicatorEngine(db)
        for symbol in args.symbols:
            n = engine.compute_and_store(symbol)
            if n == 0:
                logger.warning("%s: 0 indicator values computed — run collect_prices.py first?", symbol)
            else:
                logger.info("%s: computed and stored %d indicator values", symbol, n)
    finally:
        db.close()


if __name__ == "__main__":
    main()