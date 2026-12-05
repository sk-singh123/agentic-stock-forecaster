"""
Challenge a symbol's data against concrete, already-computed evidence —
no LLM, no Qdrant, no Ollama dependency. See critic/engine.py for why this
is deliberately rule-based rather than another prompted "be skeptical" call.

Requires the underlying data to already be computed for these symbols
(forecasts, risk metrics, screening, news) — reads and challenges, doesn't
collect or compute anything itself.

Usage:
    python scripts/run_critic.py AAPL MSFT
    python scripts/run_critic.py --watchlist demo
    python scripts/run_critic.py AAPL --threshold high_volatility=0.30
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.watchlists import DEFAULT_WATCHLIST, WATCHLISTS, resolve_watchlist
from critic.engine import DEFAULT_THRESHOLDS, CriticEngine
from database.session import SessionLocal

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_threshold(s: str) -> tuple[str, float]:
    if "=" not in s:
        raise argparse.ArgumentTypeError(f"--threshold expects criterion=value, e.g. high_volatility=0.30, got '{s}'")
    key, value = s.split("=", 1)
    return key.strip(), float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rule-based critic: challenge a symbol's data against concrete evidence.")
    parser.add_argument("symbols", nargs="*")
    parser.add_argument("--watchlist", choices=sorted(WATCHLISTS))
    parser.add_argument(
        "--threshold", action="append", type=parse_threshold, default=[],
        help=f"Override a threshold, e.g. --threshold high_volatility=0.30. Defaults: {DEFAULT_THRESHOLDS}",
    )
    args = parser.parse_args()

    if args.symbols:
        symbols = args.symbols
    elif args.watchlist:
        symbols = resolve_watchlist(args.watchlist)
    else:
        symbols = resolve_watchlist(DEFAULT_WATCHLIST)
        logger.info("No symbols or --watchlist given — defaulting to watchlist '%s': %s", DEFAULT_WATCHLIST, symbols)

    thresholds = dict(args.threshold) or None

    db = SessionLocal()
    try:
        engine = CriticEngine(db, thresholds=thresholds)
        for symbol in symbols:
            result = engine.challenge(symbol)
            level = result["confidence_level"]
            marker = {"high": "", "medium": " [MEDIUM CONFIDENCE]", "low": " [LOW CONFIDENCE]"}[level]
            print(f"\n{'=' * 60}")
            print(f"{symbol}{marker}  ({result['n_objections']} objection(s))")
            print(f"{'=' * 60}")
            if not result["objections"]:
                print("  No objections raised against the available data.")
            else:
                for obj in result["objections"]:
                    print(f"\n  [{obj['severity'].upper()}] {obj['criterion']}")
                    print(f"    Evidence: {obj['evidence']}")
                    print(f"    {obj['explanation']}")
        print()
    finally:
        db.close()


if __name__ == "__main__":
    main()