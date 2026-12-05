"""
CLI entry point for financial statement collection.

Usage:
    python scripts/collect_financials.py AAPL MSFT --source yfinance
    python scripts/collect_financials.py AAPL --source sec_edgar
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_collection.sources.sec_edgar_source import SECEdgarCollector  # noqa: E402
from data_collection.sources.yfinance_financials_source import (  # noqa: E402
    YFinanceFinancialsCollector,
)
from database.session import SessionLocal  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

COLLECTORS = {
    "yfinance": YFinanceFinancialsCollector,
    "sec_edgar": SECEdgarCollector,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect financial statement line items.")
    parser.add_argument("symbols", nargs="+", help="Ticker symbols, e.g. AAPL MSFT")
    parser.add_argument("--source", choices=COLLECTORS.keys(), default="yfinance")
    args = parser.parse_args()

    collector = COLLECTORS[args.source]()
    db = SessionLocal()
    try:
        for symbol in args.symbols:
            n = collector.collect_and_store(symbol, db)
            if n == 0:
                logger.warning("%s: 0 line items returned from %s — check the symbol/source", symbol, args.source)
            else:
                logger.info("%s: upserted %d line items from %s", symbol, n, args.source)
    finally:
        db.close()


if __name__ == "__main__":
    main()
