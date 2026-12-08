"""
Out-of-sample test of every portfolio VaR method, and of the breach-probability model.

Portfolios: five allocations of each market's 12 study stocks, reweighted monthly from past prices only.
VaR: every day's estimate uses returns before that day. Evaluation starts in early 2020, after 250 days of
portfolio returns, so it includes the March 2020 crash.
Breach model: equal-weight portfolio, refitted quarterly on the past. The headline is the same locked test
period as the forecast study; since nothing was tuned, the longer record from 2021 is shown too.

    python -m research.var_study

Writes research/results/var_study.json and docs/results/var_*.{md,png}.
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from portfolio.optimizer import ledoit_wolf_covariance, max_sharpe, min_cvar, min_variance, risk_parity
from research.data import BENCHMARK, adjusted_closes
from research.forecast_study import DEV_ORIGINS, RESULTS, TEST_ORIGINS, market_frames, origin_positions
from research.portfolio_backtest import RISK_FREE, month_starts, simulate
from research.stats import holm
from risk.breach_model import (
    VOLATILITY_ONLY, BreachConfig, BreachModel, TooFewBreaches, backend, cross_validate, quantile_var, threshold_var, walk_forward,
)
from risk.ewma_evt_var import METHOD_LABELS, METHODS, VaRConfig, filtered_scenarios, rolling_var
from risk.features import build_features, macro_from_snapshot
from risk.var_backtest import bootstrap_difference, classifier_report, reliability_table, var_backtest

CAP = 0.30
STRESS = ("2020-02-15", "2020-04-30")
LOSSES = (0.01, 0.015, 0.02, 0.03)
LONG_START = "2021-01-01"
FLAG = 0.10


def portfolio_weights(prices: pd.DataFrame, day: pd.Timestamp, risk_free: float) -> dict[str, pd.Series]:
    """Weights decided on `day` from prices strictly before it."""
    visible = prices.loc[prices.index < day]
    symbols = list(prices.columns)
    cov = ledoit_wolf_covariance(np.log(visible).diff().iloc[-252:])
    floor = min_variance(cov, CAP)
    try:
        momentum = max_sharpe(np.log(visible.iloc[-22] / visible.iloc[-253]) * 252 / 231, cov, risk_free, CAP)
    except RuntimeError:
        momentum = floor
    return {"equal_weight": pd.Series(1 / len(symbols), index=symbols), "min_variance": floor, "risk_parity": risk_parity(cov, CAP),
            "max_sharpe_momentum": momentum, "min_cvar": min_cvar(filtered_scenarios(visible.pct_change().iloc[1:]), symbols, 0.05, CAP)}


def portfolio_series(prices: pd.DataFrame, risk_free: float) -> dict[str, pd.Series]:
    days = month_starts(prices.index[254:], str(prices.index[254].date()))
    plans: dict[str, dict] = {}
    for day in days:
        for name, w in portfolio_weights(prices, day, risk_free).items():
            plans.setdefault(name, {})[day] = w
    return {name: simulate(prices, plan, days, 0.0)["returns"] for name, plan in plans.items()}


def tick_loss(returns, var, alpha) -> float:
    """Quantile loss in basis points: rewards a VaR for being both right and tight (lower is better)."""
    miss = returns + var
    return float(1e4 * np.mean((alpha - (miss < 0)) * miss))


def study_var(country: str, prices: pd.DataFrame) -> tuple[list[dict], dict]:
    config = VaRConfig.load()
    rows, keep = [], {}
    for name, returns in portfolio_series(prices, RISK_FREE[country]).items():
        rolling = rolling_var(returns, METHODS, config)
        keep[name] = rolling
        for method in METHODS:
            for alpha in config.alphas:
                var, es = rolling[f"var_{method}_{alpha:g}"], rolling[f"es_{method}_{alpha:g}"]
                stress = rolling.loc[STRESS[0]:STRESS[1]]
                hit = stress["return"] < -stress[f"var_{method}_{alpha:g}"]
                rows.append({"country": country, "portfolio": name, "method": method, "alpha": alpha,
                             **var_backtest(rolling["return"], var, alpha, es), "tick_loss_bp": tick_loss(rolling["return"], var, alpha),
                             "stress_days": len(stress), "stress_breaches": int(hit.sum()),
                             "evt_fallback_days": int(rolling["evt_fallback"].sum())})
        print(f"  {country} {name}: {rolling.index[0].date()} to {rolling.index[-1].date()}", flush=True)
    return rows, keep


def _probabilities(features, start, config) -> pd.DataFrame:
    x = features.x.dropna(axis=1, how="all")
    complete = x.dropna()
    full = walk_forward(complete, features.next_return, start, config)
    vol = walk_forward(complete, features.next_return, start, config, VOLATILITY_ONLY)
    out = full.join(vol[["p"]].rename(columns={"p": "p_vol"}), how="inner")
    return out


def study_breach(country: str, features, test_start) -> dict:
    out = {"missing_features": features.missing, "features": int(features.x.dropna(axis=1, how="all").shape[1]), "by_loss": {}}
    x = features.x.dropna(axis=1, how="all").dropna()
    for loss in LOSSES:
        config = BreachConfig.load(loss=loss)
        r = features.next_return.reindex(x.index)
        entry = {"breaches_before_test": int((r[r.index < test_start] < -loss).sum()),
                 "breaches_in_test": int((r[r.index >= test_start] < -loss).sum())}
        for label, start in (("test", test_start), ("since_2021", pd.Timestamp(LONG_START))):
            try:
                p = _probabilities(features, start, config)
            except TooFewBreaches as exc:
                entry[label] = {"skipped": str(exc)}
                continue
            y = (p["next_return"] < -loss).to_numpy()
            models = {"full": p["p"], "volatility_only": p["p_vol"], "base_rate": p["base_rate"], "full_uncalibrated": p["raw"]}
            block = {"from": str(p.index[0].date()), "to": str(p.index[-1].date()), "days": len(p), "breaches": int(y.sum()),
                     "scores": {k: classifier_report(y, v, FLAG, p["next_return"]) for k, v in models.items()},
                     "reliability": reliability_table(y, p["p"]).to_dict("records"),
                     "reliability_uncalibrated": reliability_table(y, p["raw"]).to_dict("records")}
            if y.sum() >= 5:
                block["comparisons"] = {f"{m} vs {b}": bootstrap_difference(y, p["p"], models[b], m)
                                        for m in ("roc_auc", "pr_auc", "brier") for b in ("volatility_only", "base_rate")}
            entry[label] = block
        out["by_loss"][f"{loss:g}"] = entry
    before = x.index < test_start
    out["cross_validation"] = cross_validate(x[before], features.next_return.reindex(x.index[before]), BreachConfig.load())
    return out


def study_event_var(country: str, features, test_start, alpha: float = 0.01) -> dict:
    """The two event-based VaRs against Method 2 on the same days, refitted quarterly."""
    x = features.x.dropna(axis=1, how="all").dropna()
    config = BreachConfig.load()
    test = x.index[x.index >= test_start]
    parts, grids = [], []
    for k in range(0, len(test), 63):
        block = test[k:k + 63]
        past = x.iloc[:x.index.get_loc(block[0]) - config.gap]
        r = features.next_return.reindex(past.index)
        threshold, used = threshold_var(past, r, x.loc[block], alpha, config)
        grids.append(used)
        parts.append(pd.DataFrame({"classifier_grid": threshold, "quantile_trees": quantile_var(past, r, x.loc[block], alpha, config)}, index=block))
    out = pd.concat(parts)
    out["next_return"] = features.next_return.reindex(out.index)
    # rolling_var dates a forecast by the day it is for; the features date it by the day before.
    rolling = rolling_var(features.returns, ("fhs", "fhs_evt"))
    position = features.returns.index.get_indexer(out.index) + 1
    ok = position < len(features.returns)
    out = out[ok]
    out["fhs_evt"] = rolling[f"var_fhs_evt_{alpha:g}"].reindex(features.returns.index[position[ok]]).to_numpy()
    out = out.dropna(subset=["next_return", "fhs_evt"])
    result = {"alpha": alpha, "thresholds_used": [min(map(len, grids)), max(map(len, grids))]}
    for method in ("fhs_evt", "quantile_trees", "classifier_grid"):
        valid = out.dropna(subset=[method])
        result[method] = ({**var_backtest(valid["next_return"], valid[method], alpha), "days_without_an_answer": len(out) - len(valid),
                           "tick_loss_bp": tick_loss(valid["next_return"], valid[method], alpha)}
                          if len(valid) >= 100 else {"skipped": f"an answer on only {len(valid)} of {len(out)} days",
                                                     "days_without_an_answer": len(out) - len(valid)})
    return result


def fmt(v, kind="p"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:.2%}" if kind == "pct" else f"{v:.2f}" if kind == "p" else f"{v:.1f}"


def write_docs(study: dict, curves: dict, shap_model) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "figure.dpi": 130})
    docs = RESULTS.parents[1] / "docs/results"
    docs.mkdir(parents=True, exist_ok=True)
    var = pd.DataFrame(study["var"])
    lines = ["# VaR study tables", "", "Written by `python -m research.var_study`; don't edit by hand. The discussion is in [var_study.md](../var_study.md).", ""]
    for country in ("US", "India"):
        for alpha in (0.05, 0.01, 0.001):
            part = var[(var.country == country) & (var.alpha == alpha)]
            lines += [f"## {country}, {1 - alpha:.1%} VaR", "",
                      f"{part.observations.iloc[0]} days, {part.expected_breaches.iloc[0]:.1f} breaches expected.", "",
                      "| Portfolio | Method | Breaches | Rate | Kupiec p | Independence p | Cond. coverage p | Mean excess loss | Worst excess loss | ES error | Tick loss (bp) | Mean VaR |",
                      "|---" * 12 + "|"]
            for _, r in part.iterrows():
                lines.append(f"| {r.portfolio} | {METHOD_LABELS[r.method]} | {r.breaches} | {fmt(r.breach_rate, 'pct')} | {fmt(r.kupiec_p)} | "
                             f"{fmt(r.independence_p)} | {fmt(r.conditional_coverage_p)} | {fmt(r.mean_exceedance, 'pct')} | {fmt(r.max_exceedance, 'pct')} | "
                             f"{fmt(r.get('es_error'), 'pct')} | {r.tick_loss_bp:.2f} | {fmt(r.mean_var, 'pct')} |")
            lines.append("")
    part = var[var.alpha == 0.01]
    lines += [f"## Stress: {STRESS[0]} to {STRESS[1]}", "", "99% VaR breaches, where under one is expected.", "",
              "| Market | Portfolio | " + " | ".join(METHOD_LABELS[m] for m in METHODS) + " |", "|---" * (2 + len(METHODS)) + "|"]
    for (c, p), g in part.groupby(["country", "portfolio"], sort=False):
        by = g.set_index("method")
        lines.append(f"| {c} | {p} | " + " | ".join(f"{by.stress_breaches[m]} of {by.stress_days[m]}" for m in METHODS) + " |")
    lines.append("")
    for country, block in study["breach"].items():
        lines += [f"## Breach model, {country} equal weight", "",
                  f"{block['features']} features. Not available: {', '.join(block['missing_features']) or 'none'}.", "",
                  "| Loss over | Period | Days | Breaches | Model | ROC-AUC | PR-AUC | Precision at 50% recall | Brier | Calibration error |", "|---" * 10 + "|"]
        for loss, e in block["by_loss"].items():
            for label in ("test", "since_2021"):
                b = e[label]
                if "skipped" in b:
                    lines.append(f"| {float(loss):.1%} | {label} | – | – | not trained: {b['skipped']} | – | – | – | – | – |")
                    continue
                for m, s in b["scores"].items():
                    lines.append(f"| {float(loss):.1%} | {b['from']} to {b['to']} | {b['days']} | {b['breaches']} | {m} | {fmt(s['roc_auc'])} | {fmt(s['pr_auc'])} | "
                                 f"{fmt(s['precision_at_recall'])} | {s['brier']:.4f} | {fmt(s['calibration_error'], 'pct')} |")
        lines += ["", "Full model minus baseline, with 95% block-bootstrap intervals (higher AUC and lower Brier are better):", "",
                  "| Loss over | Period | Comparison | Difference | 95% interval |", "|---|---|---|---|---|"]
        for loss, e in block["by_loss"].items():
            for label in ("test", "since_2021"):
                for name, c in e[label].get("comparisons", {}).items():
                    lines.append(f"| {float(loss):.1%} | {label} | {name} | {c['difference']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] |")
        headline = block["by_loss"]["0.02"]
        for label in ("test", "since_2021"):
            b = headline[label]
            if "skipped" not in b:
                c = b["scores"]["full"]["confusion"]
                lines += ["", f"Losses over 2%, {b['from']} to {b['to']}, flagging above {FLAG:.0%}: {c['true_positive']} breaches flagged, {c['false_negative']} missed, "
                          f"{c['false_positive']} false alarms, {c['true_negative']} quiet days. Mean return on flagged days {fmt(b['scores']['full']['mean_return_flagged'], 'pct')}, "
                          f"on other days {fmt(b['scores']['full']['mean_return_unflagged'], 'pct')}.", "",
                          "| Group | Predicted | Observed | Days | Breaches |", "|---|---|---|---|---|"]
                lines += [f"| {i + 1} | {t['predicted']:.2%} | {t['observed']:.2%} | {t['days']} | {t['breaches']:.0f} |" for i, t in enumerate(b["reliability"])]
        lines += ["", "Cross-validation before the test period (TimeSeriesSplit, 5-day gap, losses over 2%):", "", "| Fold starts | Days | Breaches | ROC-AUC | Brier |", "|---|---|---|---|---|"]
        for f in block["cross_validation"]:
            lines.append(f"| {f['test_start']} | – | – | not trained: {f['skipped']} | – |" if "skipped" in f else
                         f"| {f['test_start']} | {f['days']} | {f['breaches']} | {fmt(f['roc_auc'])} | {f['brier']:.4f} |")
        ev = study["event_var"][country]
        lines += ["", f"### 99% VaR from Method 1 against Method 2, {country}, test period", "", "| Method | Days | Breaches | Rate | Kupiec p | Tick loss (bp) | Mean VaR | Days without an answer |", "|---" * 8 + "|"]
        for m in ("fhs_evt", "quantile_trees", "classifier_grid"):
            e = ev[m]
            lines.append(f"| {m} | {e['skipped']} | – | – | – | – | – | {e['days_without_an_answer']} |" if "skipped" in e else
                         f"| {m} | {e['observations']} | {e['breaches']} | {fmt(e['breach_rate'], 'pct')} | {fmt(e['kupiec_p'])} | {e['tick_loss_bp']:.2f} | {fmt(e['mean_var'], 'pct')} | {e['days_without_an_answer']} |")
        lines.append("")
    lines += ["## Does the breach model beat volatility alone?", "", "Test period, Holm-adjusted over every row. For AUC higher is better; for Brier lower is.", "",
              "| Market | Loss over | Measure | Difference | 95% interval | Holm p |", "|---|---|---|---|---|---|"]
    lines += [f"| {t['country']} | {float(t['loss']):.1%} | {t['metric']} | {t['difference']:+.4f} | [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] | {t['p_holm']:.3f} |"
              for t in study["full_vs_volatility_only"]] + [""]
    lines += [f"![{c} VaR](var_{c.lower()}.png)\n" for c in ("US", "India")] + ["![Breach rates](var_rates.png)", ""]
    if shap_model is not None:
        lines += ["![What drives the US breach model](var_drivers.png)", ""]
    (docs / "var_tables.md").write_text("\n".join(lines), encoding="utf-8")

    for country, keep in curves.items():
        r = keep["equal_weight"]
        fig, ax = plt.subplots(figsize=(8.5, 3.8))
        ax.bar(r.index, r["return"], width=1.5, color="#cfcfcf", label="Daily return")
        for m, colour in (("historical", "#7f7f7f"), ("ewma_normal", "#ff7f0e"), ("fhs_evt", "#1f77b4")):
            ax.plot(-r[f"var_{m}_0.01"], lw=1, color=colour, label=METHOD_LABELS[m])
        hit = r[r["return"] < -r["var_fhs_evt_0.01"]]
        ax.plot(hit.index, hit["return"], "rx", ms=5, label="Breach of filtered + EVT")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_title(f"{country} equal weight: daily returns against 99% VaR")
        ax.legend(frameon=False, ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(docs / f"var_{country.lower()}.png")
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.4))
    for ax, alpha in zip(axes, (0.05, 0.01, 0.001)):
        part = var[var.alpha == alpha]
        for i, m in enumerate(METHODS):
            v = part[part.method == m].breach_rate
            ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=18)
        ax.axhline(alpha, color="black", lw=0.8, ls="--")
        ax.set_xticks(range(len(METHODS)), [METHOD_LABELS[m] for m in METHODS], rotation=40, ha="right", fontsize=7)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
        ax.set_title(f"{1 - alpha:.1%} VaR: breach rate")
        ax.set_ylim(0)
    fig.tight_layout()
    fig.savefig(docs / "var_rates.png")
    plt.close(fig)
    if shap_model is not None:
        top = shap_model["overall"][::-1]
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh([d["feature"] for d in top], [d["value"] for d in top])
        ax.set_title(f"US breach model: average size of each feature's effect ({shap_model['method']})", fontsize=9)
        fig.tight_layout()
        fig.savefig(docs / "var_drivers.png")
        plt.close(fig)


def main() -> int:
    warnings.filterwarnings("ignore")
    started = time.perf_counter()
    macro = macro_from_snapshot()
    study = {"var": [], "breach": {}, "event_var": {}, "engine": backend(), "seconds": {}}
    curves, drivers = {}, None
    for country in ("US", "India"):
        frames = market_frames(country, 12)
        prices = pd.DataFrame({s: f["adj_close"] for s, f in frames.items()})
        volumes = pd.DataFrame({s: f["volume"] for s, f in frames.items()})
        t = time.perf_counter()
        rows, curves[country] = study_var(country, prices)
        study["var"] += rows
        study["seconds"][f"{country} VaR, 5 portfolios"] = round(time.perf_counter() - t, 1)
        t = time.perf_counter()
        test_start = prices.index[origin_positions(len(prices), DEV_ORIGINS + TEST_ORIGINS)[DEV_ORIGINS]]
        benchmark = adjusted_closes([BENCHMARK[country]])[BENCHMARK[country]]
        features = build_features(prices, pd.Series(1 / 12, index=prices.columns), volumes, benchmark, macro)
        study["breach"][country] = study_breach(country, features, test_start)
        study["event_var"][country] = study_event_var(country, features, test_start)
        study["seconds"][f"{country} breach model"] = round(time.perf_counter() - t, 1)
        if country == "US":
            x = features.x.dropna(axis=1, how="all").dropna()
            try:
                drivers = BreachModel().fit(x, features.next_return).drivers(x.tail(1), top=12)
            except TooFewBreaches:
                drivers = None
    # Is the full model better than volatility alone? One test per market, threshold and metric, Holm-corrected.
    tests = {(c, loss, name): e["test"]["comparisons"][name] for c, b in study["breach"].items() for loss, e in b["by_loss"].items()
             for name in ("roc_auc vs volatility_only", "brier vs volatility_only") if "comparisons" in e["test"]}
    adjusted = holm({k: t["p_value"] for k, t in tests.items()})
    study["full_vs_volatility_only"] = [{"country": c, "loss": loss, "comparison": name, **t, "p_holm": adjusted[c, loss, name]}
                                        for (c, loss, name), t in tests.items()]
    study["drivers_us"] = drivers
    study["seconds"]["total"] = round(time.perf_counter() - started, 1)
    (RESULTS / "var_study.json").write_text(json.dumps(study, indent=1, default=float), encoding="utf-8")
    write_docs(study, curves, drivers)
    print(json.dumps(study["seconds"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
