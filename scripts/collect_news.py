"""
CLI entry point for news collection and sentiment scoring.
Requires FINNHUB_API_KEY in .env, and a running Ollama server for scoring.

Usage:
    python scripts/collect_news.py AAPL MSFT --start 2026-07-01 --end 2026-07-26
    python scripts/collect_news.py AAPL --score-only   # only score already-collected, unscored articles
"""

import argparse
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.session import SessionLocal  # noqa: E402
from news.engine import NewsEngine  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and score news for given symbols.")
    parser.add_argument("symbols", nargs="+", help="Ticker symbols, e.g. AAPL MSFT")
    parser.add_argument("--start", type=parse_date, default=date.today() - timedelta(days=7))
    parser.add_argument("--end", type=parse_date, default=date.today())
    parser.add_argument("--score-only", action="store_true", help="Skip collection, only score pending articles")
    parser.add_argument("--score-limit", type=int, default=50, help="Max articles to score per symbol per run")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        engine = NewsEngine(db)
        for symbol in args.symbols:
            if args.score_only:
                n_scored = engine.score_pending(symbol, limit=args.score_limit)
                logger.info("%s: scored %d pending article(s)", symbol, n_scored)
            else:
                n_collected, n_scored = engine.collect_and_score(symbol, args.start, args.end, score_limit=args.score_limit)
                logger.info("%s: collected %d new article(s), scored %d", symbol, n_collected, n_scored)
    finally:
        db.close()


if __name__ == "__main__":
    main()