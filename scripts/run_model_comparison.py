"""
Statistically compare two return-forecasting models for a symbol via walk-forward
rolling-origin Diebold-Mariano testing: is model A ACTUALLY more accurate than
model B for AAPL, or did it just have lower MAE on one backtest window?

COST WARNING: this refits BOTH models at every rolling origin. For cnn_lstm that
means retraining a network each time; use --step 10 or higher. gnn_lstm needs a
panel of stocks, so it's compared in `make study` instead.

Usage:
    python scripts/run_model_comparison.py AAPL arima naive
    python scripts/run_model_comparison.py AAPL cnn_lstm naive --step 20 --initial-train-size 500
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.queries import get_price_series
from database.session import SessionLocal
from forecasting import registry
from forecasting.model_comparison import compare_forecast_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODELS = {n: (lambda horizon, n=n: registry.create(n)) for n in registry.enabled("return") if n != "gnn_lstm"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Diebold-Mariano test: does model A actually beat model B?")
    parser.add_argument("symbol")
    parser.add_argument("model_a", choices=sorted(MODELS))
    parser.add_argument("model_b", choices=sorted(MODELS))
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--initial-train-size", type=int, default=252, help="Trading days before the first rolling origin (default: 252, ~1yr)")
    parser.add_argument("--step", type=int, default=5, help="Days between rolling origins (default: 5; raise it for cnn_lstm)")
    parser.add_argument("--loss", choices=["squared", "absolute"], default="squared")
    args = parser.parse_args()

    if args.model_a == args.model_b:
        print(f"\nmodel_a and model_b are both '{args.model_a}' — nothing to compare.")
        return

    db = SessionLocal()
    try:
        series = get_price_series(db, args.symbol)
        if series.empty:
            print(f"\nNo price history for {args.symbol}. Collect it first.")
            return

        n_origins_estimate = max(0, (len(series) - args.initial_train_size - args.horizon) // args.step + 1)
        print(f"\nFitting {n_origins_estimate} rolling origin(s)...\n")

        try:
            result = compare_forecast_models(
                series,
                model_factory_a=MODELS[args.model_a],
                model_factory_b=MODELS[args.model_b],
                model_name_a=args.model_a, model_name_b=args.model_b,
                horizon=args.horizon, initial_train_size=args.initial_train_size, step=args.step, loss=args.loss,
            )
        except ValueError as e:
            print(f"\n{e}")
            return

        print(f"\n{'=' * 60}")
        print(f"DIEBOLD-MARIANO TEST — {args.symbol}: {args.model_a} vs {args.model_b}")
        print(f"{'=' * 60}")
        print(f"Rolling origins compared: {result['n_origins']} (horizon={args.horizon}, step={args.step}, loss={args.loss})")
        print(f"Mean loss difference ({args.model_a} - {args.model_b}): {result['mean_loss_diff']:+.4f}")
        print(f"Model with lower observed loss: {result['lower_loss_model']}")
        if result["note"]:
            print(f"\nNOTE: {result['note']}")
        else:
            print(f"DM statistic: {result['dm_statistic']:.3f}  (p-value: {result['p_value']:.4f})")
            if result["significantly_better_model"]:
                print(f"\n-> STATISTICALLY SIGNIFICANT: '{result['significantly_better_model']}' is genuinely more accurate here.")
            else:
                print("\n-> NOT statistically significant: the observed difference could plausibly be noise")
                print(f"   given this amount of data — don't treat '{result['lower_loss_model']}' as proven better.")
        print(f"{'=' * 60}\n")
    finally:
        db.close()


if __name__ == "__main__":
    main()