"""
CLI entry point for the RAG explainer. Run the earlier pipeline phases
first (prices, financials, metrics, indicators, screening, forecasts,
risk) so there's something to explain. Requires a running Ollama server
with an embedding model pulled (`ollama pull nomic-embed-text`) and Qdrant
running (`make up` from Phase 3).

Usage:
    python scripts/run_explainer.py AAPL --question "Is this a financially healthy company?"
    python scripts/run_explainer.py AAPL --index-only
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.session import SessionLocal  # noqa: E402
from rag.explainer import StockExplainer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_QUESTION = "Based on the available data, is this stock financially healthy and how might it perform?"


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a symbol and ask questions about it via RAG.")
    parser.add_argument("symbol", help="Ticker symbol, e.g. AAPL")
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--index-only", action="store_true", help="Only index, skip asking a question")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    db = SessionLocal()
    try:
        explainer = StockExplainer(db)

        n = explainer.index_symbol(args.symbol)
        logger.info("%s: indexed %d facts", args.symbol, n)
        if n == 0:
            logger.warning("Nothing to index — run the earlier pipeline phases for %s first", args.symbol)
            return
        if args.index_only:
            return

        answer = explainer.explain(args.symbol, args.question, top_k=args.top_k)
        print(f"\nQuestion: {args.question}\n\nAnswer:\n{answer}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
