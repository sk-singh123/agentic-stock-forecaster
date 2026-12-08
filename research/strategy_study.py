"""
Portfolio methods and RL policies on the locked test period, one market at a time.

Every strategy trades the same 12 stocks over the same dates, decides at a close, trades at the next close,
and pays 15 bps on every unit traded. Most rebalance on the forecast study's monthly dates; the RL policies
choose weekly. Expected returns for the max-Sharpe variants are the forecast study's own walk-forward 20-session
forecasts, so run that first.

RL agents train on data to the end of 2021, keep their best checkpoint on 2022 to the start of the test period,
and are then run once on the test. Each is trained from five seeds; the table shows the median seed and the range.

    python -m research.strategy_study [--skip-rl]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from portfolio.optimizer import ledoit_wolf_covariance, max_sharpe, min_cvar, min_variance, risk_parity
from portfolio.significance import deflated_sharpe_ratio, paired_bootstrap_comparison
from research.data import adjusted_closes
from research.forecast_study import RESULTS, market_frames
from research.portfolio_backtest import COMMISSION_BPS, MARKET, RISK_FREE, SLIPPAGE_BPS, simulate
from research.stats import cagr, excess, max_drawdown, sharpe, sortino, volatility
from risk.ewma_evt_var import filtered_scenarios

COST = COMMISSION_BPS + SLIPPAGE_BPS
CAP = 0.30
SEEDS = (7, 17, 27, 37, 47)
RL_TRAIN_END, RL_VAL_START = "2021-12-31", "2022-01-01"
EARLIER_TRIALS = 12  # ten RL runs and two neural strategies, scored on this test period before tuning
FORECASTERS = ("arima", "cnn_lstm", "gnn_lstm")


def decision_weights(prices: pd.DataFrame, t: int, forecasts: pd.DataFrame | None, risk_free: float) -> dict[str, pd.Series]:
    """Target weights for every optimizer strategy, from prices up to and including row t."""
    visible = prices.iloc[:t + 1]
    symbols = list(prices.columns)
    r = np.log(visible).diff().iloc[-252:]
    cov = ledoit_wolf_covariance(r)
    out = {"equal_weight": pd.Series(1 / len(symbols), index=symbols),
           "min_variance": min_variance(cov, CAP), "risk_parity": risk_parity(cov, CAP),
           "min_cvar": min_cvar(filtered_scenarios(visible.pct_change().iloc[1:]), symbols, 0.05, CAP)}
    expected = {"momentum": np.log(visible.iloc[-22] / visible.iloc[-253]) * 252 / 231}
    for name in FORECASTERS:
        if forecasts is not None and name in forecasts:
            expected[name] = forecasts[name].reindex(symbols) * 252 / 20
    for name, mu in expected.items():
        try:
            out[f"max_sharpe_{name}"] = max_sharpe(mu, cov, risk_free, CAP)
        except RuntimeError:
            out[f"max_sharpe_{name}"] = out["min_variance"]  # the solver has no answer when nothing beats cash
    return out


def describe(returns: pd.Series, sim: dict, risk_free: float) -> dict:
    x = excess(returns.to_numpy(), risk_free)
    years = len(returns) / 252
    return {"CAGR": cagr(returns.to_numpy()), "volatility": volatility(returns.to_numpy()), "sharpe": sharpe(x), "sortino": sortino(x),
            "max_drawdown": max_drawdown(returns.to_numpy()), "turnover_per_year": sim["turnover"] * (sim["rebalances"] - 1) / years}


def run_market(country: str, errors: pd.DataFrame, skip_rl: bool) -> tuple[dict, pd.DataFrame]:
    frames = market_frames(country, 12)
    prices = pd.DataFrame({s: f["adj_close"] for s, f in frames.items()})
    risk_free = RISK_FREE[country]
    dates = prices.index
    part = errors[(errors.country == country) & (errors.split == "test") & (errors.group == "return") & (errors.h == 20)]
    origins = sorted(part.origin.unique())
    positions = [dates.get_loc(o) for o in origins]
    weights: dict[str, dict] = {}
    for o, t in zip(origins, positions):
        forecasts = part[part.origin == o].pivot(index="symbol", columns="model", values="forecast")
        for name, w in decision_weights(prices, t, forecasts, risk_free).items():
            weights.setdefault(name, {})[dates[t + 1]] = w  # simulate() wants the session after the last one seen

    with_cash = prices.copy()
    with_cash["CASH"] = (1 + risk_free / 252) ** np.arange(len(prices))
    sims = {name: simulate(prices, w, list(w), COST) for name, w in weights.items()}
    first = {min(weights["equal_weight"]): weights["equal_weight"][min(weights["equal_weight"])]}
    sims["buy_and_hold"] = {**simulate(prices, first, list(first), COST), "turnover": 0.0, "rebalances": 1}

    seeds: dict[str, dict[int, dict]] = {}
    timings = {}
    if not skip_rl:
        from forecasting import registry
        from rl.agents import ALGORITHMS, RLConfig, run_policy, train
        test = (origins[0], dates[-1])
        val = (RL_VAL_START, dates[positions[0] - 1])
        args = {"risk_free": risk_free, "cost_bps": COST, "max_weight": CAP}
        for algorithm in ALGORITHMS:
            started = time.perf_counter()
            for seed in SEEDS:
                model = train(algorithm, prices, (dates[0], RL_TRAIN_END), val, seed=seed, config=RLConfig(**registry.tuned(algorithm)), **args)
                picks = run_policy(model, prices, test, discrete=algorithm == "dqn", **args)
                plan = {dates[dates.get_loc(d) + 1]: w for d, w in picks.items()}
                seeds.setdefault(algorithm, {})[seed] = simulate(with_cash, plan, list(plan), COST)
            timings[algorithm] = round((time.perf_counter() - started) / len(SEEDS), 1)
            ranked = sorted(SEEDS, key=lambda s: sharpe(excess(seeds[algorithm][s]["returns"].to_numpy(), risk_free)))
            sims[algorithm] = seeds[algorithm][ranked[len(ranked) // 2]]
            print(f"  {country} {algorithm}: {timings[algorithm]} s per seed", flush=True)

    start = max(s["returns"].index[0] for s in sims.values())
    curves = pd.DataFrame({n: s["returns"].loc[start:] for n, s in sims.items()}).fillna(0.0)
    market = adjusted_closes([MARKET[country]])[MARKET[country]].reindex(dates).ffill().pct_change().reindex(curves.index).fillna(0.0)
    table = {n: describe(curves[n], sims[n], risk_free) for n in curves}
    table["market_index"] = describe(market, {"turnover": 0.0, "rebalances": 1}, risk_free)

    # Every strategy here was a chance to get lucky, and so was every RL seed.
    sharpes = [t["sharpe"] for n, t in table.items() if n not in ("market_index", *seeds)]
    sharpes += [sharpe(excess(s["returns"].loc[start:].to_numpy(), risk_free)) for a in seeds.values() for s in a.values()]
    trials = len(sharpes) + EARLIER_TRIALS
    spread = float(np.std(sharpes, ddof=1) / np.sqrt(252))
    for name in curves:
        table[name]["deflated_sharpe"] = deflated_sharpe_ratio(curves[name], trials, risk_free,
                                                               sharpe_std_across_trials=spread)["deflated_sharpe_ratio"]
        if name != "equal_weight":
            c = paired_bootstrap_comparison(curves[name], curves["equal_weight"], metric="sharpe",
                                            risk_free_rate_annual=risk_free, random_state=3)
            table[name]["sharpe_minus_equal_weight"] = c["point_diff"]
            table[name]["difference_ci95"] = [c["ci_low"], c["ci_high"]]
    for algorithm, runs in seeds.items():
        values = [sharpe(excess(s["returns"].loc[start:].to_numpy(), risk_free)) for s in runs.values()]
        table[algorithm]["sharpe_across_seeds"] = [min(values), max(values)]
    return {"period": [str(curves.index[0].date()), str(curves.index[-1].date())], "stocks": list(prices.columns),
            "risk_free": risk_free, "trials": trials, "rl_seconds_per_seed": timings,
            "strategies": dict(sorted(table.items(), key=lambda kv: -kv[1]["sharpe"]))}, curves.assign(market_index=market)


def write_docs(study: dict, curves: dict[str, pd.DataFrame]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    docs = RESULTS.parents[1] / "docs/results"
    docs.mkdir(parents=True, exist_ok=True)
    lines = ["# Portfolio and RL tables", "",
             "Written by `python -m research.strategy_study`; don't edit by hand. The discussion is in [quant_report.md](../quant_report.md).", "",
             study["note"], ""]
    for country, block in study["markets"].items():
        lines += [f"## {country}, {block['period'][0]} to {block['period'][1]}", "",
                  f"Risk-free rate {block['risk_free']:.1%}. The deflated Sharpe ratio allows for {block['trials']} trials.", "",
                  "| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Turnover a year | Deflated Sharpe | Sharpe minus equal weight [95% CI] |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name, s in block["strategies"].items():
            label = name + (f" (median of 5 seeds; range {s['sharpe_across_seeds'][0]:.2f} to {s['sharpe_across_seeds'][1]:.2f})"
                            if "sharpe_across_seeds" in s else "")
            diff = (f"{s['sharpe_minus_equal_weight']:+.2f} [{s['difference_ci95'][0]:+.2f}, {s['difference_ci95'][1]:+.2f}]"
                    if "difference_ci95" in s else "–")
            dsr = f"{s['deflated_sharpe']:.2f}" if "deflated_sharpe" in s else "–"
            lines.append(f"| {label} | {s['CAGR']:.1%} | {s['volatility']:.1%} | {s['sharpe']:.2f} | {s['sortino']:.2f} | "
                         f"{s['max_drawdown']:.1%} | {s['turnover_per_year']:.1f}x | {dsr} | {diff} |")
        lines += ["", f"![{country} growth of 1](strategies_{country.lower()}.png)", ""]
        fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
        shown = [n for n in ("equal_weight", "min_variance", "min_cvar", "max_sharpe_arima", "max_sharpe_gnn_lstm", "ppo", "dqn", "market_index")
                 if n in curves[country]]
        for n in shown:
            ax.plot((1 + curves[country][n]).cumprod(), label=n, lw=2 if n == "equal_weight" else 1.1,
                    color="black" if n == "equal_weight" else None)
        ax.set_title(f"{country}: growth of 1 over the locked test period, after costs", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(docs / f"strategies_{country.lower()}.png")
        plt.close(fig)
    (docs / "strategy_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-rl", action="store_true", help="light install: no RL agents")
    args = parser.parse_args()
    path = RESULTS / "forecast_errors.parquet"
    if not path.exists():
        raise SystemExit("Run `python -m research.forecast_study` first: this uses its saved forecasts.")
    errors = pd.read_parquet(path)
    markets, curves = {}, {}
    for country in ("US", "India"):
        markets[country], curves[country] = run_market(country, errors, args.skip_rl)
    study = {"markets": markets, "costs_bps": COST, "max_weight": CAP,
             "note": "Locked test period, after 15 bps per unit traded. These are today's large caps applied to the past "
                     "(survivorship bias), which flatters every strategy and equal weight most. About three years is too "
                     "short to tell strategies with similar Sharpe ratios apart."}
    (RESULTS / "strategy_comparison.json").write_text(json.dumps(study, indent=1, default=float), encoding="utf-8")
    pd.concat(curves, axis=1).to_parquet(RESULTS / "strategy_daily_returns.parquet")
    write_docs(study, curves)
    for country, block in markets.items():
        print(country, {n: round(s["sharpe"], 2) for n, s in block["strategies"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
