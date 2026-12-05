"""
CLI entry point for building the stock relationship graph.
Run collect_prices.py, compute_metrics.py, compute_indicators.py, and
compute_correlations.py first.

Usage:
    python scripts/build_graph.py AAPL MSFT GOOGL AMZN --threshold 0.5
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.session import SessionLocal  # noqa: E402
from graph.builder import GraphBuilder  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the stock relationship graph.")
    parser.add_argument("symbols", nargs="+", help="Ticker symbols, e.g. AAPL MSFT GOOGL AMZN")
    parser.add_argument("--threshold", type=float, default=0.5, help="Minimum correlation for an edge (default: 0.5)")
    parser.add_argument("--window", type=int, default=90, help="Correlation window in trading days (default: 90)")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        builder = GraphBuilder(db, correlation_threshold=args.threshold, correlation_window_days=args.window)
        snapshot = builder.build_graph(args.symbols)

        print(f"\nGraph: {len(snapshot.symbols)} nodes, {len(snapshot.edge_index) // 2} undirected edges")
        print(f"Feature schema: {snapshot.feature_names}\n")
        seen = set()
        for (i, j), w in zip(snapshot.edge_index, snapshot.edge_weights):
            if (j, i) in seen:
                continue
            seen.add((i, j))
            print(f"  {snapshot.symbols[i]} -- {snapshot.symbols[j]}  corr={w:.3f}")
    finally:
        db.close()


if __name__ == "__main__":
    main()