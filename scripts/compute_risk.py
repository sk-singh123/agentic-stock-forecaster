"""
CLI entry point for risk analysis. Run collect_prices.py for both your
symbols AND the benchmark (default SPY) first. For portfolio concentration,
also run compute_correlations.py first.

Usage:
    python scripts/compute_risk.py AAPL MSFT GOOGL --benchmark SPY
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.session import SessionLocal  # noqa: E402
from risk.engine import RiskEngine  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute risk metrics for given symbols.")
    parser.add_argument("symbols", nargs="+", help="Ticker symbols, e.g. AAPL MSFT GOOGL")
    parser.add_argument("--benchmark", default="SPY", help="Benchmark symbol for beta (default: SPY)")
    parser.add_argument("--window", type=int, default=252, help="Trailing trading days (default: 252)")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        engine = RiskEngine(db, window_days=args.window, benchmark_symbol=args.benchmark)
        for symbol in args.symbols:
            n = engine.compute_and_store(symbol)
            if n == 0:
                logger.warning("%s: 0 risk metrics computed — insufficient price history?", symbol)
            else:
                results = engine.compute_for_symbol(symbol)
                parts = ", ".join(f"{k}={v:.4f}" for k, v in results.items())
                logger.info("%s: %s", symbol, parts)

        if len(args.symbols) > 1:
            concentration = engine.compute_portfolio_concentration(args.symbols)
            if concentration is not None:
                print(f"\nPortfolio concentration (avg pairwise correlation): {concentration:.4f}")
            else:
                print("\nPortfolio concentration: unavailable (run compute_correlations.py first)")
    finally:
        db.close()


if __name__ == "__main__":
    main()