"""
Statistically compare two forecasting models for a symbol via walk-forward
rolling-origin Diebold-Mariano testing — "is NHITS ACTUALLY more accurate
than ARIMA for AAPL, or did it just have lower MAE on one backtest window."

COST WARNING: this refits BOTH models at every rolling origin. For nhits,
this means retraining the neural network repeatedly — use --step 5 or
higher (or avoid comparing nhits this way) unless you're prepared to wait.

Usage:
    python scripts/run_model_comparison.py AAPL nhits arima
    python scripts/run_model_comparison.py AAPL ensemble naive --horizon 14 --initial-train-size 200
    python scripts/run_model_comparison.py MSFT nhits ensemble --step 10
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.queries import get_price_series
from database.session import SessionLocal
from forecasting.engine import DEFAULT_MODELS
from forecasting.model_comparison import compare_forecast_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diebold-Mariano test: does model A actually beat model B?")
    parser.add_argument("symbol")
    parser.add_argument("model_a", choices=sorted(DEFAULT_MODELS))
    parser.add_argument("model_b", choices=sorted(DEFAULT_MODELS))
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--initial-train-size", type=int, default=252, help="Trading days before the first rolling origin (default: 252, ~1yr)")
    parser.add_argument("--step", type=int, default=5, help="Days between rolling origins (default: 5 — raise this for nhits to limit retraining cost)")
    parser.add_argument("--loss", choices=["squared", "absolute"], default="squared")
    args = parser.parse_args()

    if args.model_a == args.model_b:
        print(f"\nmodel_a and model_b are both '{args.model_a}' — nothing to compare.")
        return

    if "nhits" in (args.model_a, args.model_b) and args.step < 5:
        logger.warning(
            "Comparing nhits with --step=%d means retraining a neural network at every %d-day origin — "
            "this may take a long time. Consider --step 10 or higher.", args.step, args.step,
        )

    db = SessionLocal()
    try:
        series = get_price_series(db, args.symbol)
        if series.empty:
            print(f"\nNo price history for {args.symbol}. Collect it first.")
            return

        n_origins_estimate = max(0, (len(series) - args.initial_train_size - args.horizon) // args.step + 1)
        if "nhits" in (args.model_a, args.model_b):
            print(
                f"\nAbout to fit {n_origins_estimate} rolling origin(s) — nhits will be fully retrained at "
                f"EACH one. This can take a while and will print PyTorch Lightning's training log for every "
                f"single fit; that's expected, not a hang. Progress is logged every 10 origins.\n"
                f"(Raise --initial-train-size or --step to reduce this count, or press Ctrl+C to cancel.)\n"
            )
        else:
            print(f"\nFitting {n_origins_estimate} rolling origin(s)...\n")

        try:
            result = compare_forecast_models(
                series,
                model_factory_a=DEFAULT_MODELS[args.model_a],
                model_factory_b=DEFAULT_MODELS[args.model_b],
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