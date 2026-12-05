"""
Turns research/results/forecast_errors.parquet into the tables in docs/forecast_study.md:
MASE and MAPE per model and horizon with origin-cluster bootstrap CIs, Diebold-Mariano
tests against naive with a Holm correction, and error analysis by sector and volatility regime.
Optionally logs each model to a local MLflow store.

    python -m research.forecast_summary [--mlflow]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from forecasting.model_comparison import diebold_mariano_test
from research.forecast_study import RESULTS
from research.stats import diebold_mariano, holm

N_BOOT = 2000


def cluster_bootstrap_mean(frame: pd.DataFrame, column: str, seed: int = 0) -> tuple[float, float, float]:
    """Resample whole origins: stocks on the same date share a market move, so they aren't independent."""
    per_origin = frame.groupby("origin")[column].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_origin), size=(N_BOOT, len(per_origin)))
    sums, counts = per_origin["sum"].to_numpy()[idx].sum(1), per_origin["count"].to_numpy()[idx].sum(1)
    draws = sums / counts
    return float(frame[column].mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    errors = pd.read_parquet(RESULTS / "forecast_errors.parquet")
    run = json.loads((RESULTS / "forecast_run.json").read_text())
    models = [m for m in ("naive", "drift", "ets", "theta", "arima", "lag_ridge", "nhits") if m in set(errors.model)]

    # Compare models only on (stock, origin) pairs every model forecast, so a failed fit can't help a model.
    complete = errors.groupby(["symbol", "origin", "h"]).model.transform("nunique") == len(models)
    common = errors[complete].copy()

    table = []
    for model in models:
        for h in run["horizons"]:
            part = common[(common.model == model) & (common.h == h)]
            mase, lo, hi = cluster_bootstrap_mean(part, "scaled_abs_error")
            table.append({"model": model, "h": h, "n": len(part), "MASE": mase, "MASE_lo": lo, "MASE_hi": hi,
                          "MAPE": part["ape"].mean(), "MAPE_median": part["ape"].median()})
    table = pd.DataFrame(table)

    # Panel DM: average the loss differential across stocks at each origin, then test that series.
    dm, pvals = {}, {}
    naive = common[common.model == "naive"].set_index(["symbol", "origin", "h"])["scaled_abs_error"]
    for model in models:
        if model == "naive":
            continue
        for h in run["horizons"]:
            mine = common[(common.model == model) & (common.h == h)].set_index(["symbol", "origin", "h"])["scaled_abs_error"]
            diff = (mine - naive.reindex(mine.index)).groupby(level="origin").mean().sort_index()
            result = diebold_mariano(diff.to_numpy(), h=1)  # origins are 21 sessions apart; windows don't overlap
            dm[(model, h)] = result
            pvals[(model, h)] = result["p_value"]
    adjusted = holm({k: v for k, v in pvals.items() if np.isfinite(v)})

    # Per-stock DM with the project's existing test, at h=5 on each stock's own origin series.
    per_stock = {}
    for model in models:
        if model == "naive":
            continue
        p_stock = {}
        for symbol, part in common[common.h == 5].groupby("symbol"):
            a = part[part.model == model].sort_values("origin")
            b = part[part.model == "naive"].sort_values("origin")
            if len(a) >= 8 and len(a) == len(b):
                test = diebold_mariano_test(a["actual"].to_numpy(), a["forecast"].to_numpy(), b["forecast"].to_numpy(),
                                            h=1, loss="absolute")
                if test.get("p_value") is not None and np.isfinite(test["p_value"]):
                    p_stock[symbol] = (test["p_value"], test["mean_loss_diff"])
        adj = holm({s: p for s, (p, _) in p_stock.items()})
        per_stock[model] = {"stocks_tested": len(p_stock),
                            "better_than_naive_after_holm": sum(adj[s] < 0.05 and p_stock[s][1] < 0 for s in adj),
                            "worse_than_naive_after_holm": sum(adj[s] < 0.05 and p_stock[s][1] > 0 for s in adj)}

    # Error analysis at h=10: by sector, and by trailing 60-day volatility tercile at the origin.
    h10 = common[common.h == 10].copy()
    h10["vol_regime"] = pd.qcut(h10["vol60"], 3, labels=["calm", "normal", "volatile"])
    by_sector = h10.pivot_table(index="sector", columns="model", values="scaled_abs_error", aggfunc="mean")
    by_regime = h10.pivot_table(index="vol_regime", columns="model", values="scaled_abs_error", aggfunc="mean",
                                observed=True)
    by_country = h10.pivot_table(index="country", columns="model", values="scaled_abs_error", aggfunc="mean")

    summary = {"run": run, "n_stocks": common.symbol.nunique(), "n_origins": common.origin.nunique(),
               "table": table.round(4).to_dict(orient="records"),
               "dm_vs_naive": [{"model": m, "h": h, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                        for k, v in r.items()},
                                "p_holm": round(adjusted.get((m, h), np.nan), 4)} for (m, h), r in dm.items()],
               "per_stock_dm_h5": per_stock,
               "by_sector_h10": by_sector.round(3).to_dict(), "by_vol_regime_h10": by_regime.round(3).to_dict(),
               "by_country_h10": by_country.round(3).to_dict(),
               "vol_tercile_edges": [round(float(x), 3) for x in h10["vol60"].quantile([1 / 3, 2 / 3])]}
    (RESULTS / "forecast_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")

    if args.mlflow:
        import mlflow
        # MLflow 3 retired the plain-file store; a local SQLite file keeps it offline and in one place.
        mlflow.set_tracking_uri(f"sqlite:///{RESULTS.parent.parent / 'mlruns.db'}")
        mlflow.set_experiment("rolling-origin-forecast-study")
        for model in models:
            with mlflow.start_run(run_name=model):
                mlflow.log_params({"model": model, "snapshot_end": run["snapshot_end"], "train_days": run["train_days"],
                                   "origins": run["origins"], "step": run["step"], "stocks": summary["n_stocks"]})
                for row in table[table.model == model].itertuples():
                    mlflow.log_metrics({f"mase_h{row.h}": row.MASE, f"mape_h{row.h}": row.MAPE})
                if model == "nhits" and run.get("nhits"):
                    mlflow.log_params({f"nhits_{k}": v for k, v in (run.get("nhits_config") or {}).items()})
                    mlflow.log_metric("nhits_fit_seconds_mean", float(np.mean(run["nhits"]["fit_seconds"])))
    print(table.pivot(index="model", columns="h", values="MASE").round(3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
