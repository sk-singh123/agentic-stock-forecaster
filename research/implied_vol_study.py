"""
Does the option market forecast volatility better than GARCH?

VIX and India VIX are the 30-day volatilities implied by S&P 500 and NIFTY 50 option prices. Every 21 sessions, with
no overlap, each forecast is compared with the index's realized volatility over the next 21 sessions. The models see
prices up to that close only.

Implied volatility includes a premium for bearing risk, so it's also scored after scaling it by its own past ratio to
realized volatility, learned only from windows that had already ended.

    python -m research.implied_vol_study

Writes research/results/implied_vol.json and docs/results/implied_vol.{md,png}.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from forecasting import registry
from forecasting.backtesting import qlike
from research.data import BENCHMARK, adjusted_closes
from research.forecast_study import RESULTS
from research.stats import diebold_mariano, holm
from risk.features import macro_from_snapshot

HORIZON = 21
MIN_TRAIN = 500
MODELS = ("rolling_std", "ewma", "garch", "egarch", "gjr_garch")
INDEX = {"US": ("vix", "VIX"), "India": ("india_vix", "India VIX")}
LABELS = {"implied": "Implied, raw", "implied_scaled": "Implied, premium removed", "rolling_std": "Rolling std", "ewma": "EWMA", "garch": "GARCH",
          "egarch": "EGARCH", "gjr_garch": "GJR-GARCH"}


def realized_volatility(prices: pd.Series) -> pd.Series:
    """Annualized volatility of the 21 sessions AFTER each date; NaN where they haven't all happened."""
    squared = np.log(prices).diff() ** 2
    return np.sqrt(squared.rolling(HORIZON).sum().shift(-HORIZON) * 252 / HORIZON)


def premium_scale(implied: pd.Series, realized: pd.Series) -> pd.Series:
    """Root-mean-square realized over implied volatility, from windows that ended by each date."""
    ok = realized.notna() & implied.notna()
    r2, i2 = (realized ** 2).where(ok).shift(HORIZON), (implied ** 2).where(ok).shift(HORIZON)
    return np.sqrt(r2.expanding(252).sum() / i2.expanding(252).sum())


def forecasts(country: str) -> pd.DataFrame:
    prices = adjusted_closes([BENCHMARK[country]])[BENCHMARK[country]].dropna()
    implied = macro_from_snapshot()[INDEX[country][0]].reindex(prices.index, method="ffill", limit=5) / 100
    realized = realized_volatility(prices)
    scale = premium_scale(implied, realized)
    rows = []
    for t in range(len(prices) - 1 - HORIZON, MIN_TRAIN, -HORIZON):
        row = {"date": prices.index[t], "realized": realized.iloc[t], "implied": implied.iloc[t],
               "implied_scaled": implied.iloc[t] * scale.iloc[t]}
        for name in MODELS:
            row[name] = registry.create(name).fit(prices.iloc[:t + 1]).predict(HORIZON).annualized_volatility()
        rows.append(row)
    return pd.DataFrame(rows).set_index("date").sort_index()


def encompassing(table: pd.DataFrame, model: str = "garch") -> dict:
    """Log realized volatility on log implied and log model volatility: which still matters given the other?"""
    import statsmodels.api as sm
    logs = np.log(table[["realized", "implied", model]])
    fits = {"both": ["implied", model], "implied": ["implied"], "model": [model]}
    out = {}
    for key, columns in fits.items():
        fit = sm.OLS(logs["realized"], sm.add_constant(logs[columns])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        out[key] = {"r2": float(fit.rsquared), "coefficients": {c: float(fit.params[c]) for c in columns},
                    "p": {c: float(fit.pvalues[c]) for c in columns}}
    return out


def study_market(country: str) -> tuple[dict, pd.DataFrame]:
    table = forecasts(country)
    loss = pd.DataFrame({m: qlike(table["realized"] ** 2, table[m] ** 2) for m in table.columns.drop("realized")})
    scores = {m: {"qlike": float(loss[m].mean()), "mean_volatility": float(table[m].mean()),
                  "rmse": float(np.sqrt(((table[m] - table["realized"]) ** 2).mean())),
                  "log_correlation": float(np.corrcoef(np.log(table[m]), np.log(table["realized"]))[0, 1])} for m in loss}
    tests = {f"{i} vs {m}": diebold_mariano((loss[i] - loss[m]).to_numpy()) for i in ("implied", "implied_scaled") for m in MODELS}
    return {"index": BENCHMARK[country], "implied_from": INDEX[country][1], "windows": len(table), "from": str(table.index[0].date()),
            "to": str(table.index[-1].date()), "mean_realized": float(table["realized"].mean()), "scores": scores,
            "implied_above_realized": float((table["implied"] > table["realized"]).mean()),
            "premium_points": float(100 * (table["implied"] - table["realized"]).mean()),
            "tests": tests, "encompassing": encompassing(table)}, table


def write_docs(study: dict, tables: dict[str, pd.DataFrame]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    docs = RESULTS.parents[1] / "docs/results"
    lines = ["# Implied against model volatility: tables", "",
             "Written by `python -m research.implied_vol_study`; don't edit by hand. The discussion is in [implied_vol_study.md](../implied_vol_study.md).", ""]
    for country, b in study["markets"].items():
        lines += [f"## {country}: {b['implied_from']} and {b['index']}, {b['windows']} windows, {b['from']} to {b['to']}", "",
                  f"Realized volatility averaged {b['mean_realized']:.1%}. {b['implied_from']} was above it in {b['implied_above_realized']:.0%} of windows, "
                  f"by {b['premium_points']:.1f} points on average.", "",
                  "| Forecast | QLIKE | RMSE (points) | Correlation with realized (logs) | Average forecast | Raw implied against it | Holm p | Premium-removed implied against it | Holm p |", "|---" * 9 + "|"]
        for m, s in sorted(b["scores"].items(), key=lambda kv: kv[1]["qlike"]):
            t = [b["tests"].get(f"{i} vs {m}") for i in ("implied", "implied_scaled")]
            lines.append(f"| {LABELS[m]} | {s['qlike']:.3f} | {100 * s['rmse']:.1f} | {s['log_correlation']:.2f} | {s['mean_volatility']:.1%} | "
                         + " | ".join(f"{x['mean_diff']:+.3f} | {x['p_holm']:.2f}" if x else "– | –" for x in t) + " |")
        lines += ["", "Lower QLIKE is better, so a negative difference favors implied volatility."]
        e = b["encompassing"]
        lines += ["", "Regression of log realized volatility, with Newey-West errors:", "", "| Regressors | R² | Implied | GARCH |", "|---|---|---|---|"]
        for key, label in (("implied", "Implied only"), ("model", "GARCH only"), ("both", "Both")):
            cell = [f"{e[key]['coefficients'][c]:.2f} ({'p < 0.001' if e[key]['p'][c] < 0.001 else 'p = ' + format(e[key]['p'][c], '.3f')})" if c in e[key]["coefficients"] else "–" for c in ("implied", "garch")]
            lines.append(f"| {label} | {e[key]['r2']:.2f} | {cell[0]} | {cell[1]} |")
        lines.append("")
    lines += ["![Implied, GARCH and realized volatility](implied_vol.png)", ""]
    (docs / "implied_vol.md").write_text("\n".join(lines), encoding="utf-8")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "figure.dpi": 130})
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6))
    for ax, (country, t) in zip(axes, tables.items()):
        ax.fill_between(t.index, t["realized"], color="#d9d9d9", label="Realized over the next 21 sessions", step="post")
        ax.plot(t["implied"], color="#d62728", lw=1.3, label=INDEX[country][1])
        ax.plot(t["garch"], color="#1f77b4", lw=1.3, label="GARCH forecast")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_title(f"{country}: {BENCHMARK[country]}", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(docs / "implied_vol.png")
    plt.close(fig)


def main() -> int:
    warnings.filterwarnings("ignore")
    markets, tables = {}, {}
    for country in INDEX:
        markets[country], tables[country] = study_market(country)
    adjusted = holm({(c, m): t["p_value"] for c, b in markets.items() for m, t in b["tests"].items()})
    for (c, m), p in adjusted.items():
        markets[c]["tests"][m]["p_holm"] = p
    study = {"horizon": HORIZON, "tests": len(adjusted), "markets": markets}
    (RESULTS / "implied_vol.json").write_text(json.dumps(study, indent=1), encoding="utf-8")
    write_docs(study, tables)
    print((RESULTS.parents[1] / "docs/results/implied_vol.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
