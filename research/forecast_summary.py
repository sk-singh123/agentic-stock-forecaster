"""
Turns research/results/forecast_errors.parquet into tables and plots: docs/results/forecast_*.{md,png}
and research/results/forecast_summary.json. Scores come from the locked test dates only.

    python -m research.forecast_summary [--mlflow]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from forecasting.backtesting import kupiec_test, qlike
from research.forecast_study import RESULTS
from research.stats import diebold_mariano, holm

DOCS = RESULTS.parents[1] / "docs/results"
ORDER = ["naive", "arima", "cnn_lstm", "gnn_lstm", "rolling_std", "ewma", "arch", "garch", "egarch", "gjr_garch",
         "mc_gbm", "mc_gbm_garch", "mc_bootstrap"]
N_BOOT = 2000


def cluster_bootstrap(frame: pd.DataFrame, column: str, seed: int = 0) -> tuple[float, float]:
    """95% interval for a mean, resampling whole forecast dates: stocks on one date share a market move."""
    g = frame.groupby("origin_id")[column].agg(["sum", "count"]).to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), size=(N_BOOT, len(g)))
    draws = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def panel_dm(frame: pd.DataFrame, loss: str, models: list[str], baselines: list[str], horizons) -> list[dict]:
    """Diebold-Mariano against each baseline, Holm-corrected over every model, horizon and baseline in this call.

    The loss difference is averaged over all stocks in both markets at each monthly date, and that series of
    averages is tested. The k-th US and k-th Indian dates are a few days apart, so they count as one observation.
    """
    wide = frame.pivot_table(index=["h", "origin_id", "country", "symbol"], columns="model", values=loss)
    rows, p = [], {}
    for base in baselines:
        for model in models:
            if model == base:
                continue
            for h in horizons:
                diff = (wide.loc[h, model] - wide.loc[h, base]).dropna().groupby("origin_id").mean().sort_index()
                test = diebold_mariano(diff.to_numpy(), h=1)  # windows don't overlap
                rows.append({"model": model, "baseline": base, "h": h, **test})
                if np.isfinite(test["p_value"]):
                    p[model, base, h] = test["p_value"]
    adjusted = holm(p)
    for r in rows:
        r["p_holm"] = adjusted.get((r["model"], r["baseline"], r["h"]), np.nan)
        r["verdict"] = ("no difference" if not r["p_holm"] < 0.05 else "better" if r["mean_diff"] < 0 else "worse")
    return rows


def return_scores(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame[frame.group == "return"].copy()
    f["scaled_abs_error"] = (f.forecast - f.actual).abs() / f.scale
    f["sq"] = (100 * (f.forecast - f.actual)) ** 2
    f["right_way"] = np.where(f.forecast == 0, np.nan, np.sign(f.forecast) == np.sign(f.actual))
    f["up"] = f.actual > 0
    for k in (80, 95):
        f[f"in_{k}"] = (f.actual >= f[f"lower_{k}"]) & (f.actual <= f[f"upper_{k}"])
    rows = []
    for (model, h), g in f.groupby(["model", "h"]):
        low, high = cluster_bootstrap(g, "scaled_abs_error")
        called = g[g.forecast != 0]
        dates = [c for _, c in g.groupby(["country", "origin_id"]) if c.forecast.nunique() > 1]
        like_vol = [c.forecast.corr(c.vol60, method="spearman") for c in dates]
        ic = [c.forecast.corr(c.actual, method="spearman") for c in dates]
        rows.append({"model": model, "h": h, "n": len(g), "MASE": g.scaled_abs_error.mean(), "MASE_lo": low, "MASE_hi": high,
                     "RMSE_pct": np.sqrt(g.sq.mean()), "direction": g.right_way.mean(), "share_up": g.up.mean(),
                     "share_called": len(called) / len(g), "up_when_called": called.up.mean() if len(called) else np.nan,
                     "share_called_down": (g.forecast < 0).mean(), "rank_like_volatility": np.mean(like_vol) if like_vol else np.nan,
                     "coverage_80": g.in_80.mean(), "coverage_95": g.in_95.mean(), "CRPS_pct": 100 * g.crps.mean(),
                     "mean_forecast_pct": 100 * g.forecast.mean(), "mean_actual_pct": 100 * g.actual.mean(),
                     "rank_ic": np.mean(ic) if ic else np.nan,
                     "rank_ic_t": np.mean(ic) / np.std(ic, ddof=1) * np.sqrt(len(ic)) if len(ic) > 2 else np.nan})
    table = pd.DataFrame(rows)
    naive = table[table.model == "naive"].set_index("h")["MASE"]
    table["vs_naive"] = table.MASE / table.h.map(naive)
    return table


def volatility_frame(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame[frame.group == "volatility"].copy()
    # Per-day variance in squared percent, so horizons are comparable.
    f["fv"], f["rv"] = 1e4 * f.forecast / f.h, 1e4 * f.actual / f.h
    f["qlike"] = qlike(f.rv, f.fv)
    f["mse"] = (f.rv - f.fv) ** 2
    return f


def volatility_scores(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, h), g in f.groupby(["model", "h"]):
        rows.append({"model": model, "h": h, "n": len(g), "QLIKE": g.qlike.mean(), "MSE": g.mse.mean(),
                     "forecast_vol": np.sqrt(252 * g.fv.mean()) / 100, "realized_vol": np.sqrt(252 * g.rv.mean()) / 100})
    return pd.DataFrame(rows)


def risk_scores(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame[frame.group == "price_paths"].copy()
    rows = []
    for (model, h), g in f.groupby(["model", "h"]):
        row = {"model": model, "h": h, "n": len(g), "CRPS_pct": 100 * g.crps.mean()}
        for k in (80, 95):
            row[f"coverage_{k}"] = ((g.actual >= g[f"lower_{k}"]) & (g.actual <= g[f"upper_{k}"])).mean()
        for level in (95, 99):
            breach = g.loss > g[f"var_{level}"]
            test = kupiec_test(int(breach.sum()), len(g), 1 - level / 100)
            row.update({f"breach_{level}": test["rate"], f"kupiec_p_{level}": test["p_value"],
                        f"cvar_error_{level}_pct": 100 * (g.loss[breach] - g[f"cvar_{level}"][breach]).mean() if breach.any() else np.nan})
        row["prob_loss"], row["share_lost"] = g.prob_loss.mean(), (g.loss > 0).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def markdown(table: pd.DataFrame, value: str, digits: int = 3, percent: bool = False) -> str:
    wide = table.pivot(index="model", columns="h", values=value).reindex([m for m in ORDER if m in set(table.model)])
    fmt = (lambda v: "–" if pd.isna(v) else f"{v:.1%}") if percent else (lambda v: "–" if pd.isna(v) else f"{v:.{digits}f}")
    lines = ["| Model | " + " | ".join(f"h={h}" for h in wide) + " |", "|---" * (wide.shape[1] + 1) + "|"]
    return "\n".join(lines + [f"| {m} | " + " | ".join(fmt(v) for v in row) + " |" for m, row in zip(wide.index, wide.to_numpy())])


def dm_markdown(rows: list[dict], horizons, digits=3) -> str:
    out = ["| Model | Against | " + " | ".join(f"h={h}" for h in horizons) + " |", "|---" * (2 + len(horizons)) + "|"]
    keys = list(dict.fromkeys((r["model"], r["baseline"]) for r in rows))
    by = {(r["model"], r["baseline"], r["h"]): r for r in rows}
    for m, b in keys:
        cells = [f"{by[m, b, h]['mean_diff']:+.{digits}f} (p={by[m, b, h]['p_holm']:.2f})"
                 + (f" **{by[m, b, h]['verdict']}**" if by[m, b, h]["verdict"] != "no difference" else "") for h in horizons]
        out.append(f"| {m} | {b} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def plots(returns, volatility, risk, dm_returns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 130})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(DOCS / name)
        plt.close(fig)

    models = [m for m in ORDER if m in set(returns.model) and m != "naive"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, m in enumerate(models):
        g = returns[returns.model == m].sort_values("h")
        x = np.arange(len(g)) + (i - (len(models) - 1) / 2) * 0.15
        d = [next(r for r in dm_returns if r["model"] == m and r["h"] == h) for h in g.h]
        half = [1.96 * abs(r["mean_diff"] / r["dm"]) if r["dm"] else 0 for r in d]
        ax.errorbar(x, [r["mean_diff"] for r in d], yerr=half, fmt="o", capsize=3, label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(g)), [f"{h} session{'s' if h > 1 else ''}" for h in g.h])
    ax.set_ylabel("MASE minus naive's MASE")
    ax.set_title("Return models against naive (below 0 is better), 95% intervals", fontsize=10)
    ax.legend(frameon=False, ncol=3)
    save(fig, "forecast_returns.png")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    base = volatility[volatility.model == "rolling_std"].set_index("h").QLIKE
    for m in [m for m in ORDER if m in set(volatility.model) and m != "rolling_std"]:
        g = volatility[volatility.model == m].set_index("h").sort_index()
        ax.plot(range(len(g)), g.QLIKE - base, marker="o", label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(base)), [f"{h} session{'s' if h > 1 else ''}" for h in base.index])
    ax.set_ylabel("QLIKE minus rolling std's")
    ax.set_title("Volatility models against a 60-day rolling standard deviation (below 0 is better)", fontsize=10)
    ax.legend(frameon=False, ncol=3)
    save(fig, "forecast_volatility.png")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharex=True)
    for ax, level in zip(axes, (95, 99)):
        for m in [m for m in ORDER if m in set(risk.model)]:
            g = risk[risk.model == m].sort_values("h")
            ax.plot(range(len(g)), g[f"breach_{level}"], marker="o", label=m)
        ax.axhline(1 - level / 100, color="black", lw=0.8, ls="--")
        ax.set_xticks(range(len(g)), g.h)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
        ax.set_title(f"{level}% VaR: share of losses beyond it", fontsize=10)
        ax.set_xlabel("sessions ahead")
        ax.set_ylim(0)
    axes[0].legend(frameon=False)
    save(fig, "forecast_var.png")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    errors = pd.read_parquet(RESULTS / "forecast_errors.parquet")
    run = json.loads((RESULTS / "forecast_run.json").read_text(encoding="utf-8"))
    horizons = run["horizons"]
    test = errors[errors.split == "test"]
    # Score a model only where every model in its group has a forecast, so a failed fit can't help it.
    per_group = test.groupby("group").model.nunique()
    complete = test.groupby(["group", "country", "symbol", "origin_id", "h"]).model.transform("nunique") == test.group.map(per_group)
    test = test[complete]

    returns = return_scores(test)
    dm_frame = test[test.group == "return"].assign(loss=lambda d: (d.forecast - d.actual).abs() / d.scale)
    ret_models = [m for m in ORDER if m in set(returns.model) and m != "naive"]
    dm_returns = panel_dm(dm_frame, "loss", ret_models, ["naive"], horizons)
    dm_crps = panel_dm(dm_frame, "crps", ret_models, ["naive"], horizons)
    vol_frame = volatility_frame(test)
    volatility = volatility_scores(vol_frame)
    vol_models = [m for m in ("arch", "garch", "egarch", "gjr_garch") if m in set(volatility.model)]
    dm_vol = panel_dm(vol_frame, "qlike", vol_models, ["rolling_std", "ewma"], horizons)
    risk = risk_scores(test)
    seconds = (errors[errors.h == horizons[0]].groupby("model").fit_seconds.agg(["mean", "max"])
               .reindex([m for m in ORDER if m in set(errors.model)]))
    kept = errors[errors.model.isin(["cnn_lstm", "gnn_lstm"])].drop_duplicates(["model", "country", "origin_id"])
    epochs = {m: {"fits": len(g), "kept_naive_start": int((g.best_epoch == 0).sum()), "median_epoch": float(g.best_epoch.median())}
              for m, g in kept.groupby("model")} if "best_epoch" in errors else {}
    by_regime = (dm_frame[dm_frame.h == 10].assign(regime=lambda d: pd.qcut(d.vol60, 3, labels=["calm", "normal", "volatile"]))
                 .pivot_table(index="regime", columns="model", values="loss", observed=True).round(3))
    dev = return_scores(errors[errors.split == "dev"])

    summary = {"run": run, "returns": returns.round(5).to_dict("records"), "dm_returns_vs_naive": dm_returns,
               "dm_crps_vs_naive": dm_crps, "volatility": volatility.round(5).to_dict("records"), "dm_volatility": dm_vol,
               "risk": risk.round(5).to_dict("records"), "fit_seconds": seconds.round(3).to_dict("index"),
               "neural_early_stopping": epochs, "mase_h10_by_volatility_regime": by_regime.to_dict(),
               "dev_returns": dev.round(5).to_dict("records")}
    (RESULTS / "forecast_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")

    DOCS.mkdir(parents=True, exist_ok=True)
    dates = run["markets"]
    calls = returns[returns.model != "naive"]
    n = returns.n.max()
    text = f"""# Forecast study tables

Written by `python -m research.forecast_summary`; don't edit by hand. The discussion is in [forecast_study.md](../forecast_study.md).

Locked test period: {run['test_origins']} monthly forecast dates per market, US {dates['US']['test'][0]} to {dates['US']['test'][-1]}, India {dates['India']['test'][0]} to {dates['India']['test'][-1]}. {sum(len(m['stocks']) for m in dates.values())} stocks, {n} forecasts per model and horizon. Failed fits: {run['failed_fits'] or 'none'}.

## Return models

MASE (absolute log-return error over the mean absolute one-day log return; lower is better). Every horizon past one day is above 1 even for naive, so compare within a column.

{markdown(returns, 'MASE')}

Difference from naive, with Holm-adjusted p-values over all {len(dm_returns)} tests (negative is better than naive):

{dm_markdown(dm_returns, horizons)}

RMSE, in percent:

{markdown(returns, 'RMSE_pct')}

Directional accuracy, where the model forecast a move at all (naive never does, and a network that early stopping left at its starting point doesn't either):

{markdown(calls, 'direction', percent=True)}

What "always up" scores on the same rows. A model with the same number as here has learned nothing about direction:

{markdown(calls, 'up_when_called', percent=True)}

How often it forecast a fall:

{markdown(calls, 'share_called_down', percent=True)}

CRPS, in percent (lower is better), and its difference from naive:

{markdown(returns, 'CRPS_pct')}

{dm_markdown([{**r, 'mean_diff': 100 * r['mean_diff']} for r in dm_crps], horizons)}

Coverage of the 80% and 95% intervals:

{markdown(returns, 'coverage_80', percent=True)}

{markdown(returns, 'coverage_95', percent=True)}

Rank correlation between forecast and outcome across stocks on the same date, averaged over dates (t-statistic below). Zero means the model can't tell which stocks will do better:

{markdown(calls, 'rank_ic')}

{markdown(calls, 'rank_ic_t', 2)}

Rank correlation between the forecast and the stock's own recent volatility. Near 1 means the model ranks stocks simply by how volatile they are:

{markdown(calls, 'rank_like_volatility', 2)}

Average forecast, in percent:

{markdown(returns, 'mean_forecast_pct', 2)}

Average outcome: {', '.join(f"{returns[(returns.model == 'naive') & (returns.h == h)].mean_actual_pct.iloc[0]:.2f}% at h={h}" for h in horizons)}.

![Return models against naive](forecast_returns.png)

## Volatility models

QLIKE against realized variance (lower is better):

{markdown(volatility, 'QLIKE')}

Difference in QLIKE, Holm-adjusted over all {len(dm_vol)} tests (negative is better than the baseline):

{dm_markdown(dm_vol, horizons)}

MSE of daily variance, in percent to the fourth power:

{markdown(volatility, 'MSE', 1)}

![Volatility models](forecast_volatility.png)

## Monte Carlo models

Share of losses beyond the 95% VaR (target 5%) and Kupiec p-values. Stocks on one date move together, so these p-values reject too easily:

{markdown(risk, 'breach_95', percent=True)}

{markdown(risk, 'kupiec_p_95')}

Share beyond the 99% VaR (target 1%) and Kupiec p-values:

{markdown(risk, 'breach_99', percent=True)}

{markdown(risk, 'kupiec_p_99')}

CVaR 95% error in percentage points (actual average loss beyond VaR, minus predicted CVaR; positive means the model understated it):

{markdown(risk, 'cvar_error_95_pct', 2)}

Coverage of the 80% and 95% intervals:

{markdown(risk, 'coverage_80', percent=True)}

{markdown(risk, 'coverage_95', percent=True)}

![VaR breach rates](forecast_var.png)

## Runtime

Seconds per stock per forecast date. The neural models train one network for 12 stocks; their time is shared between them.

| Model | Mean | Max |
|---|---|---|
""" + "\n".join(f"| {m} | {r['mean']:.3f} | {r['max']:.3f} |" for m, r in seconds.iterrows()) + "\n"
    (DOCS / "forecast_tables.md").write_text(text, encoding="utf-8")
    plots(returns, volatility, risk, dm_returns)

    if args.mlflow:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{RESULTS.parent.parent / 'mlruns.db'}")
        mlflow.set_experiment("rolling-origin-forecast-study")
        for group, table, metric in (("return", returns, "MASE"), ("volatility", volatility, "QLIKE"), ("price_paths", risk, "CRPS_pct")):
            for model, g in table.groupby("model"):
                with mlflow.start_run(run_name=model):
                    mlflow.log_params({"model": model, "group": group, "snapshot_end": run["snapshot_end"],
                                       "test_origins": run["test_origins"]})
                    mlflow.log_metrics({f"{metric.lower()}_h{r.h}": getattr(r, metric) for r in g.itertuples()})
    print(markdown(returns, "MASE"), markdown(volatility, "QLIKE"), sep="\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
