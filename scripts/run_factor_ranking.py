"""
Cross-sectional multi-factor ranking — "why is NVDA ranked above AMD,"
answered with real attribution across momentum/value/quality/growth/
low-vol/sentiment, not just a single forecast number.

Requires the underlying data to already be collected/computed for these
symbols (prices, financial metrics, risk metrics, news sentiment) — this
script only reads and ranks, it doesn't collect anything itself.

Usage:
    python scripts/run_factor_ranking.py AAPL MSFT NVDA JPM
    python scripts/run_factor_ranking.py --watchlist demo
    python scripts/run_factor_ranking.py --watchlist demo --weight quality=3.0 --weight momentum=0.5
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.watchlists import DEFAULT_WATCHLIST, WATCHLISTS, resolve_watchlist
from database.session import SessionLocal
from factors.engine import CATEGORIES, DEFAULT_CATEGORY_WEIGHTS, FactorEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_weight(s: str) -> tuple[str, float]:
    if "=" not in s:
        raise argparse.ArgumentTypeError(f"--weight expects category=value, e.g. quality=2.0, got '{s}'")
    category, value = s.split("=", 1)
    return category.strip(), float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-sectional multi-factor stock ranking.")
    parser.add_argument("symbols", nargs="*")
    parser.add_argument("--watchlist", choices=sorted(WATCHLISTS))
    parser.add_argument(
        "--weight", action="append", type=parse_weight, default=[],
        help=f"Override a category weight, e.g. --weight quality=2.0. Categories: {list(CATEGORIES)}. "
             f"Can be passed multiple times. Unmentioned categories keep the default weight of 1.0.",
    )
    args = parser.parse_args()

    if args.symbols:
        symbols = args.symbols
    elif args.watchlist:
        symbols = resolve_watchlist(args.watchlist)
    else:
        symbols = resolve_watchlist(DEFAULT_WATCHLIST)
        logger.info("No symbols or --watchlist given — defaulting to watchlist '%s': %s", DEFAULT_WATCHLIST, symbols)

    weights = dict(DEFAULT_CATEGORY_WEIGHTS)
    weights.update(dict(args.weight))

    db = SessionLocal()
    try:
        try:
            result = FactorEngine(db).rank_universe(symbols, weights=weights)
        except ValueError as e:
            print(f"\n{e}")
            return

        print(f"\n{'=' * 72}")
        print(f"FACTOR RANKING — universe of {result['universe_size']} symbols")
        print(f"Weights: {weights}")
        print(f"{'=' * 72}")

        for rank, row in enumerate(result["ranking"], 1):
            score = row["composite_score"]
            score_str = f"{score:+.2f}" if score is not None else "n/a"
            print(f"\n#{rank}  {row['symbol']}   Composite: {score_str}   "
                  f"({row['n_categories_available']}/{len(CATEGORIES)} categories available)")
            for category in CATEGORIES:
                cat_score = row["category_scores"][category]
                bar = f"{cat_score:+.2f}" if cat_score is not None else "  n/a"
                print(f"    {category:<10} {bar}")

        print(f"\n{'=' * 72}")
        print("NOTE: scores are CROSS-SECTIONAL z-scores within THIS universe only —")
        print("re-running with a different symbol list will change every score. Category")
        print("weights are an arbitrary starting point, not a validated/backtested scheme.")
        print(f"{'=' * 72}\n")
    finally:
        db.close()


if __name__ == "__main__":
    main()