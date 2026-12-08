"""
Walk-forward backtest of the app's own stock selection, one market at a time, in local currency.

At the first session of each month the selector (screening.selection.select, the same code
the dashboard uses) sees prices only up to the previous close. The new weights are traded
at the next close, so they earn returns from the session after that. Between rebalances
the holdings drift with prices. Turnover is measured against those drifted weights, and
every unit traded pays commission plus slippage.

Benchmarks: the market (SPY for the US, ^NSEI for India) and an equal-weight portfolio of
the whole curated universe, rebalanced on the same dates at the same cost.

    python -m research.portfolio_backtest
"""

from __future__ import annotations

import json
import math
from itertools import product

import numpy as np
import pandas as pd

from config.market_universe import MARKET_UNIVERSE
from portfolio.significance import deflated_sharpe_ratio, paired_bootstrap_comparison
from research.data import adjusted_closes
from research.forecast_study import RESULTS
from research.stats import METRICS, block_bootstrap_ci, excess
from screening.selection import select

COMMISSION_BPS = 10
SLIPPAGE_BPS = 5
EVAL_START = "2019-07-01"
PERIODS = ["1 year", "6 months"]
MARKET = {"US": "SPY", "India": "^NSEI"}
RISK_FREE = {"US": 0.04, "India": 0.065}   # flat assumptions: roughly today's short-term rates, not each year's
HEADLINE = {"n": 5, "preference": "Balanced", "cap": 0.30}   # the dashboard's defaults, fixed before looking
GRID = list(product([5, 8], ["Conservative", "Balanced", "Growth"]))


def month_starts(index: pd.DatetimeIndex, start: str) -> list[pd.Timestamp]:
    eligible = index[index >= pd.Timestamp(start)]
    return list(pd.Series(eligible, index=eligible).groupby(eligible.to_period("M")).first())


def simulate(prices: pd.DataFrame, weights_at: dict, rebalance_dates: list, cost_bps: float) -> dict:
    """Daily returns of a drifting portfolio traded one session after each decision."""
    returns = prices.pct_change().fillna(0.0)
    dates = prices.index
    trade_on = {dates[dates.get_loc(d) + 1]: d for d in rebalance_dates if dates.get_loc(d) + 1 < len(dates)}
    holdings = pd.Series(0.0, index=prices.columns)
    daily, turnovers = [], []
    for day in dates[dates.get_loc(min(trade_on)):]:
        if day in trade_on:
            target = pd.Series(weights_at[trade_on[day]]).reindex(prices.columns).fillna(0.0)
            traded = float((target - holdings).abs().sum())
            turnovers.append(traded / 2)
            cost = traded * cost_bps / 10_000
            holdings = target
        else:
            cost = 0.0
        day_return = float((holdings * returns.loc[day]).sum())
        daily.append((day, day_return - cost))
        grown = holdings * (1 + returns.loc[day])
        holdings = grown / grown.sum() if grown.sum() > 0 else grown
    series = pd.Series(dict(daily)).sort_index()
    return {"returns": series, "turnover": float(np.mean(turnovers[1:])) if len(turnovers) > 1 else float("nan"),
            "rebalances": len(turnovers)}


def selector_weights(prices, country, dates, n, preference, cap):
    weights, failures = {}, []
    sectors = list(MARKET_UNIVERSE[country])
    for decision in dates:
        visible = prices.loc[prices.index < decision]           # strictly before the decision session
        try:
            chosen = select(visible, country, sectors, PERIODS, n, cap, preference, as_of=visible.index[-1])
            weights[decision] = chosen["weights"]
        except ValueError as exc:
            # The selector refuses (too few eligible stocks): keep last month's portfolio and say so.
            failures.append(f"{decision.date()}: {str(exc)[:160]}")
            weights[decision] = weights[max(weights)] if weights else {}
    return weights, failures


def wilson(successes, trials, z=1.96):
    if trials == 0:
        return (math.nan, math.nan)
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return centre - half, centre + half


def describe(returns: pd.Series, seed: int, risk_free: float) -> dict:
    out = {}
    for name, metric in METRICS.items():
        fn = (lambda r, m=metric: m(excess(r, risk_free))) if name in ("Sharpe", "Sortino") else metric
        point, lo, hi = block_bootstrap_ci(returns, fn, seed=seed)
        out[name] = {"value": point, "ci95": [lo, hi]}
    return out


def run_country(country: str) -> dict:
    # dict.fromkeys: a stock listed under two sectors must still be one column.
    universe = list(dict.fromkeys(s for sectors in MARKET_UNIVERSE[country].values() for s in sectors))
    benchmark = MARKET[country]
    panel = adjusted_closes(universe + [benchmark])
    stocks = panel[universe].dropna(axis=1, thresh=int(0.95 * len(panel)))
    excluded = sorted(set(universe) - set(stocks.columns))
    stocks = stocks.ffill(limit=3)
    dates = month_starts(stocks.dropna(how="all").index, EVAL_START)
    cost = COMMISSION_BPS + SLIPPAGE_BPS

    variants = {}
    for n, preference in GRID:
        weights, failures = selector_weights(stocks, country, dates, n, preference, HEADLINE["cap"])
        sim = simulate(stocks.ffill(), weights, dates, cost)
        variants[f"N={n}, {preference}"] = {"sim": sim, "failures": failures, "weights": weights}

    equal = {d: {s: 1 / stocks.shape[1] for s in stocks.columns} for d in dates}
    ew = simulate(stocks.ffill(), equal, dates, cost)
    market = panel[benchmark].ffill().pct_change().reindex(ew["returns"].index).fillna(0.0)

    headline_key = f"N={HEADLINE['n']}, {HEADLINE['preference']}"
    head = variants[headline_key]["sim"]
    common = head["returns"].index.intersection(market.index)
    strat, mkt, eqw = head["returns"].loc[common], market.loc[common], ew["returns"].loc[common]

    monthly = lambda r: (1 + r).groupby(r.index.to_period("M")).prod() - 1  # noqa: E731
    beat = int((monthly(strat) > monthly(mkt)).sum())
    months = len(monthly(strat))

    risk_free = RISK_FREE[country]
    sharpes = {k: float(METRICS["Sharpe"](excess(v["sim"]["returns"].loc[common], risk_free))) for k, v in variants.items()}
    best = max(sharpes, key=sharpes.get)
    dsr = deflated_sharpe_ratio(variants[best]["sim"]["returns"].loc[common], n_trials=len(GRID), risk_free_rate_annual=risk_free,
                                sharpe_std_across_trials=float(np.std(list(sharpes.values()), ddof=1) / np.sqrt(252)))

    last_weights = variants[headline_key]["weights"][dates[-1]]
    return {
        "country": country, "benchmark": benchmark, "period": [str(common[0].date()), str(common[-1].date())],
        "universe_size": stocks.shape[1], "excluded_short_history": excluded, "rebalances": head["rebalances"],
        "costs_bps_per_unit_traded": cost,
        "headline": {"config": headline_key, "cap": HEADLINE["cap"], "metrics": describe(strat, 1, risk_free),
                     "avg_monthly_turnover": head["turnover"], "selector_failures": variants[headline_key]["failures"],
                     "months_without_a_fresh_selection": len(variants[headline_key]["failures"]),
                     "hit_rate_vs_market": {"months_beaten": beat, "months": months,
                                            "rate": beat / months, "ci95": wilson(beat, months)},
                     "latest_weights": last_weights},
        "market": {"metrics": describe(mkt, 2, risk_free)},
        "equal_weight": {"metrics": describe(eqw, 3, risk_free), "avg_monthly_turnover": ew["turnover"]},
        "vs_market": paired_bootstrap_comparison(strat, mkt, metric="sharpe", risk_free_rate_annual=risk_free, random_state=4),
        "vs_equal_weight": paired_bootstrap_comparison(strat, eqw, metric="sharpe", risk_free_rate_annual=risk_free, random_state=5),
        "all_variants_sharpe": sharpes, "best_variant": best, "deflated_sharpe_best_of_6": dsr,
        "curves": {"strategy": strat, "market": mkt, "equal_weight": eqw},
    }


def main() -> int:
    from analysis import snapshot
    RESULTS.mkdir(parents=True, exist_ok=True)
    results, curves = {}, {}
    for country in ("US", "India"):
        result = run_country(country)
        curves[country] = pd.DataFrame(result.pop("curves"))
        results[country] = result
        h = result["headline"]["metrics"]
        print(f"{country}: Sharpe {h['Sharpe']['value']:.2f} [{h['Sharpe']['ci95'][0]:.2f}, {h['Sharpe']['ci95'][1]:.2f}] "
              f"vs market {result['market']['metrics']['Sharpe']['value']:.2f}, "
              f"EW {result['equal_weight']['metrics']['Sharpe']['value']:.2f}")
    results["snapshot_end"] = snapshot.manifest()["end"]
    results["settings"] = {"commission_bps": COMMISSION_BPS, "slippage_bps": SLIPPAGE_BPS, "eval_start": EVAL_START, "risk_free": RISK_FREE,
                           "periods": PERIODS, "headline": HEADLINE, "grid": GRID, "bootstrap": "moving block, 20 days, 2000 draws"}
    (RESULTS / "portfolio_backtest.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    pd.concat(curves, axis=1).to_parquet(RESULTS / "portfolio_daily_returns.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
