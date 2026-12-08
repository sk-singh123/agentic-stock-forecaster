"""
CLI entry point for forecasting. Run collect_prices.py first.

Usage:
    python scripts/run_forecasting.py AAPL MSFT --horizon 14
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.session import SessionLocal  # noqa: E402
from forecasting.engine import ForecastingEngine  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest and forecast prices for given symbols.")
    parser.add_argument("symbols", nargs="+", help="Ticker symbols, e.g. AAPL MSFT")
    parser.add_argument("--horizon", type=int, default=14, help="Forecast horizon in trading days (default: 14)")
    parser.add_argument("--test-size", type=int, default=30, help="Backtest holdout size (default: 30)")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        engine = ForecastingEngine(db, test_size=args.test_size)
        engine.load_panel(args.symbols)
        for symbol in args.symbols:
            print(f"\n{symbol}:")
            results = engine.run_default_suite(symbol, args.horizon)
            for model_name, r in results.items():
                if "error" in r:
                    print(f"  {model_name:<13} FAILED: {r['error']}")
                elif "skipped" in r:
                    print(f"  {model_name:<13} skipped: {r['skipped']}")
                elif r["backtest"] is None:
                    print(f"  {model_name:<13} skipped (insufficient history)")
                elif r.get("target") == "volatility":
                    bt = r["backtest"]
                    print(f"  {model_name:<13} QLIKE={bt['qlike']:.3f}  volatility forecast {r['annualized_volatility']:.1%} a year")
                else:
                    bt = r["backtest"]
                    mape_str = f"{bt['mape']:.2f}%" if bt["mape"] is not None else "n/a"
                    print(f"  {model_name:<13} MAE={bt['mae']:.3f}  RMSE={bt['rmse']:.3f}  MAPE={mape_str}  (forecasted {r['n_forecasted']} days)")
    finally:
        db.close()


if __name__ == "__main__":
    main()