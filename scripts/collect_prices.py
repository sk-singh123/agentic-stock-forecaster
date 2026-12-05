"""
CLI entry point for market data collection.

Usage:
    python scripts/collect_prices.py AAPL MSFT GOOGL --start 2026-01-01 --end 2026-07-17
    python scripts/collect_prices.py AAPL --source alpha_vantage --start 2026-07-01 --end 2026-07-15
    python scripts/collect_prices.py --watchlist demo --start 2018-01-01 --end 2026-08-24
"""

import argparse
import logging
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.watchlists import DEFAULT_WATCHLIST, WATCHLISTS, resolve_watchlist  # noqa: E402
from data_collection.sources.alpha_vantage_source import AlphaVantageCollector  # noqa: E402
from data_collection.sources.yfinance_source import YFinanceCollector  # noqa: E402
from database.session import SessionLocal  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

COLLECTORS = {
    "yfinance": YFinanceCollector,
    "alpha_vantage": AlphaVantageCollector,
}


def parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect daily OHLCV prices into the database.")
    parser.add_argument("symbols", nargs="*", help="Ticker symbols, e.g. AAPL MSFT. Omit and use --watchlist instead.")
    parser.add_argument("--watchlist", choices=sorted(WATCHLISTS))
    parser.add_argument("--source", choices=COLLECTORS.keys(), default="yfinance")
    parser.add_argument("--start", type=parse_date, required=True)
    parser.add_argument("--end", type=parse_date, required=True)
    args = parser.parse_args()

    if args.symbols:
        symbols = args.symbols
    elif args.watchlist:
        symbols = resolve_watchlist(args.watchlist)
    else:
        symbols = resolve_watchlist(DEFAULT_WATCHLIST)
        logger.info("No symbols or --watchlist given — defaulting to watchlist '%s': %s", DEFAULT_WATCHLIST, symbols)

    collector = COLLECTORS[args.source]()
    db = SessionLocal()
    try:
        for symbol in symbols:
            n = collector.collect_and_store(symbol, args.start, args.end, db)
            logger.info("%s: upserted %d rows from %s", symbol, n, args.source)
    finally:
        db.close()


if __name__ == "__main__":
    main()