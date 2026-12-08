"""
Walk-forward study of every forecasting model on the frozen snapshot.

24 stocks (12 US, 12 NSE) and 48 monthly forecast dates per market. The first 12 are for development;
the last 36 are the locked test period, and nothing was chosen by looking at them. research/tune.py picked the
networks' settings on the first 12.

At each date every model sees all of a stock's history up to that close (an expanding window) and
nothing after it. Forecasts run 20 sessions and are scored at 1, 5, 10 and 20. Dates are 21 sessions
apart, so no two scored windows overlap. Inside the neural models, training labels end at least 5
sessions before the validation block begins (purged and embargoed).

    python -m research.forecast_study [--test-origins 36] [--skip-neural]

Writes research/results/forecast_errors.parquet, one row per model, stock, date and horizon.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from forecasting import registry
from forecasting.backtesting import crps
from forecasting.models.monte_carlo_model import risk_measures
from research.data import sector_of, study_universe

RESULTS = Path(__file__).resolve().parent / "results"
HORIZONS = (1, 5, 10, 20)
MAX_H = max(HORIZONS)
MIN_TRAIN = 750
STEP = 21
DEV_ORIGINS, TEST_ORIGINS = 12, 36


def market_frames(country: str, per_country: int) -> dict[str, pd.DataFrame]:
    """One market's study stocks on their common trading dates, adjusted close and volume."""
    from analysis import snapshot
    from research.data import country_of

    frames = {s: snapshot.price_frame(s)[["adj_close", "volume"]].dropna()
              for s in study_universe(per_country) if country_of(s) == country}
    dates = None
    for f in frames.values():
        dates = f.index if dates is None else dates.intersection(f.index)
    return {s: f.loc[dates] for s, f in frames.items()}


def origin_positions(n_dates: int, n_origins: int) -> list[int]:
    """Row numbers of monthly forecast dates, oldest first, counted back from the last one with MAX_H sessions after it."""
    last = n_dates - 1 - MAX_H
    positions = sorted(last - k * STEP for k in range(n_origins))
    if positions[0] < MIN_TRAIN:
        raise ValueError(f"not enough history for {n_origins} forecast dates after a {MIN_TRAIN}-session training window")
    return positions


def score(result, logp: np.ndarray, t: int) -> list[dict]:
    """Rows for one forecast made at row t, one per horizon. `logp` is the stock's whole log-price history."""
    r = np.diff(logp)
    scale = float(np.mean(np.abs(r[max(0, t - MIN_TRAIN):t])))
    rows = []
    for h in HORIZONS:
        row = {"model": result.model, "group": result.target, "h": h, "scale": scale, "fit_seconds": result.fit_seconds,
               "vol60": float(np.std(r[t - 60:t], ddof=1) * np.sqrt(252))}
        if result.target == "volatility":
            row.update(forecast=result.cumulative_variance()[h - 1], actual=float(np.sum(r[t:t + h] ** 2)))
        else:
            actual = float(logp[t + h] - logp[t])
            row.update(forecast=result.point[h - 1], actual=actual, crps=crps(result, h, actual),
                       **{f"{side}_{k}": getattr(result, side)[k][h - 1] for side in ("lower", "upper") for k in (80, 95)})
            if result.target == "price_paths":
                row.update(risk_measures(result.samples[:, h - 1]), loss=1 - np.exp(actual))
        rows.append(row)
    return rows


def _stock_job(args):
    symbol, frame, positions, models = args
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    logp = np.log(frame["adj_close"].to_numpy())
    rows = []
    for k, t in enumerate(positions):
        history = frame.iloc[:t + 1]
        for name in models:
            tag = {"symbol": symbol, "origin": frame.index[t], "origin_id": k}
            try:
                result = registry.create(name).fit(history).predict(MAX_H)
                rows += [{**tag, **r} for r in score(result, logp, t)]
            except Exception as exc:  # noqa: BLE001 - a failed fit is recorded, not hidden
                rows.append({**tag, "model": name, "failed": f"{type(exc).__name__}: {exc}"[:200]})
    return rows


def _neural_rows(frames, positions, name):
    rows = []
    logp = {s: np.log(f["adj_close"].to_numpy()) for s, f in frames.items()}
    for k, t in enumerate(positions):
        model = registry.model_class(name)(**registry.tuned(name))
        started = time.perf_counter()
        results = model.fit_panel({s: f.iloc[:t + 1] for s, f in frames.items()}).predict_all(MAX_H)
        seconds = (time.perf_counter() - started) / len(frames)
        for symbol, result in results.items():
            result.fit_seconds = seconds  # one network serves every stock, so share its cost
            rows += [{"symbol": symbol, "origin": frames[symbol].index[t], "origin_id": k,
                      "best_epoch": result.params["best_epoch"], **r} for r in score(result, logp[symbol], t)]
        print(f"  {name} {frames[next(iter(frames))].index[t].date()}: {seconds * len(frames):.1f} s, "
              f"kept epoch {result.params['best_epoch']}", flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-country", type=int, default=12)
    parser.add_argument("--test-origins", type=int, default=TEST_ORIGINS)
    parser.add_argument("--dev-origins", type=int, default=DEV_ORIGINS)
    parser.add_argument("--skip-neural", action="store_true", help="light install: statistical models only")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()

    from analysis import snapshot
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")  # for the worker processes
    light = [m for g in registry.TARGET_GROUPS for m in registry.enabled(g) if not registry.is_heavy(m)]
    rows, seconds, markets = [], {}, {}
    for country in ("US", "India"):
        frames = market_frames(country, args.per_country)
        n_dates = len(next(iter(frames.values())))
        positions = origin_positions(n_dates, args.dev_origins + args.test_origins)
        index = next(iter(frames.values())).index
        markets[country] = {"stocks": list(frames), "first_date": str(index[0].date()),
                            "dev": [str(index[p].date()) for p in positions[:args.dev_origins]],
                            "test": [str(index[p].date()) for p in positions[args.dev_origins:]]}
        print(f"{country}: {len(frames)} stocks, {len(positions)} forecast dates, "
              f"{index[positions[0]].date()} to {index[positions[-1]].date()}", flush=True)
        started = time.perf_counter()
        # Spawned, not forked: forking after torch has started its threads can hang.
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            jobs = [(s, f, positions, light) for s, f in frames.items()]
            fresh = [r for chunk in pool.map(_stock_job, jobs) for r in chunk]
        seconds[f"{country} statistical"] = round(time.perf_counter() - started, 1)
        for name in [] if args.skip_neural else [m for m in registry.enabled("return") if registry.is_heavy(m)]:
            started = time.perf_counter()
            fresh += _neural_rows(frames, positions, name)
            seconds[f"{country} {name}"] = round(time.perf_counter() - started, 1)
        for r in fresh:
            r["country"] = country
            r["split"] = "dev" if r["origin_id"] < args.dev_origins else "test"
        rows += fresh

    frame = pd.DataFrame(rows)
    frame["sector"] = frame["symbol"].map(sector_of())
    failed = frame[frame["failed"].notna()] if "failed" in frame else frame.iloc[:0]
    ok = frame[frame["failed"].isna()].drop(columns="failed") if "failed" in frame else frame
    RESULTS.mkdir(parents=True, exist_ok=True)
    ok.to_parquet(RESULTS / "forecast_errors.parquet", index=False)
    meta = {"snapshot_end": snapshot.manifest()["end"], "horizons": list(HORIZONS), "step": STEP, "min_train": MIN_TRAIN,
            "dev_origins": args.dev_origins, "test_origins": args.test_origins, "markets": markets,
            "models": sorted(ok["model"].unique()), "wall_seconds": seconds,
            "failed_fits": failed.groupby("model").size().to_dict(),
            "environment": {"python": platform.python_version(), "cpus": os.cpu_count()}}
    (RESULTS / "forecast_run.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "markets"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
