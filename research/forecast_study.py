"""
Rolling-origin forecast study on the frozen snapshot.

Every model sees exactly the same training windows: at each monthly origin, the
last TRAIN_DAYS sessions up to that date. Forecasts run MAX_H sessions ahead and
are scored at horizons 1, 5, 10 and 20. Origins are 21 sessions apart, so no two
forecast windows of the same stock overlap.

    python -m research.forecast_study                 # statistical models only
    python -m research.forecast_study --nhits         # plus a global NHITS per origin (CPU, slow)

Outputs research/results/forecast_errors.parquet and forecast_summary.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import country_of, sector_of

RESULTS = Path(__file__).resolve().parent / "results"
HORIZONS = (1, 5, 10, 20)
MAX_H = max(HORIZONS)
TRAIN_DAYS = 750
STEP = 21
STAT_MODELS = ("naive", "drift", "ets", "theta", "arima", "lag_ridge")
SEED = 7


def _model(name):
    from forecasting.workflow import factories
    return factories([name], MAX_H)[name]()


def _path(name, train):
    result = _model(name).fit(train).predict(MAX_H)
    path = np.asarray(result[0] if isinstance(result, tuple) else result, dtype=float)
    if path.shape != (MAX_H,) or not np.isfinite(path).all():
        raise ValueError("invalid forecast")
    return path


def origin_positions(index: pd.DatetimeIndex, n_origins: int) -> list[pd.Timestamp]:
    """Monthly origins counted back from the last date that still has MAX_H sessions of actuals after it."""
    last = len(index) - 1 - MAX_H
    return sorted(index[last - k * STEP] for k in range(n_origins))


def stock_errors(args):
    symbol, series, origins = args
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    rows = []
    for origin in origins:
        t = series.index.get_indexer([origin])[0]
        if t < TRAIN_DAYS or t + MAX_H >= len(series):
            continue
        train = series.iloc[t - TRAIN_DAYS + 1:t + 1]
        actual = series.iloc[t + 1:t + 1 + MAX_H].to_numpy()
        scale = float(np.mean(np.abs(np.diff(train.to_numpy()))))
        trailing_vol = float(np.log(train).diff().iloc[-60:].std() * np.sqrt(252))
        for name in STAT_MODELS:
            started = time.perf_counter()
            try:
                path = _path(name, train)
            except Exception:  # noqa: BLE001 - a failed fit is recorded, not hidden
                rows.append({"symbol": symbol, "origin": origin, "model": name, "h": None, "failed": True})
                continue
            seconds = time.perf_counter() - started
            rows += [{"symbol": symbol, "origin": origin, "model": name, "h": h, "failed": False,
                      "forecast": path[h - 1], "actual": actual[h - 1], "scale": scale, "vol60": trailing_vol,
                      "fit_seconds": seconds} for h in HORIZONS]
    return rows


def nhits_errors(panel: pd.DataFrame, origins, max_steps=300, input_size=120):
    """One global NHITS per origin, trained on every study stock's last TRAIN_DAYS log prices."""
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NHITS

    rows, fit_seconds = [], []
    for origin in origins:
        t = panel.index.get_indexer([origin])[0]
        window = panel.iloc[t - TRAIN_DAYS + 1:t + 1].dropna(axis=1)
        future = panel.iloc[t + 1:t + 1 + MAX_H]
        long = pd.concat([pd.DataFrame({"unique_id": s, "ds": np.arange(len(window)), "y": np.log(window[s].to_numpy())})
                          for s in window.columns])
        model = NHITS(h=MAX_H, input_size=input_size, max_steps=max_steps, scaler_type="robust", random_seed=SEED,
                      early_stop_patience_steps=5, val_check_steps=25, logger=False, enable_checkpointing=False,
                      enable_progress_bar=False, enable_model_summary=False, accelerator="cpu")
        nf = NeuralForecast(models=[model], freq=1)
        started = time.perf_counter()
        nf.fit(df=long, val_size=MAX_H)
        fit_seconds.append(time.perf_counter() - started)
        predicted = nf.predict().pivot(index="ds", columns="unique_id", values="NHITS")
        for s in window.columns:
            path = np.exp(predicted[s].to_numpy())
            train = window[s]
            scale = float(np.mean(np.abs(np.diff(train.to_numpy()))))
            vol = float(np.log(train).diff().iloc[-60:].std() * np.sqrt(252))
            rows += [{"symbol": s, "origin": origin, "model": "nhits", "h": h, "failed": False, "forecast": path[h - 1],
                      "actual": future[s].iloc[h - 1], "scale": scale, "vol60": vol,
                      "fit_seconds": fit_seconds[-1] / len(window.columns)} for h in HORIZONS]
    return rows, fit_seconds, nf


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--origins", type=int, default=24)
    parser.add_argument("--per-country", type=int, default=12)
    parser.add_argument("--nhits", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    from analysis import snapshot
    from research.data import adjusted_closes, study_universe

    symbols = study_universe(args.per_country)
    panel = adjusted_closes(symbols)
    # A common trading-day index per market is not needed: each stock uses its own sessions,
    # and origins are matched to the nearest earlier session of that stock.
    origins_by_symbol = {}
    for s in symbols:
        series = panel[s].dropna()
        origins_by_symbol[s] = origin_positions(series.index, args.origins)

    started = time.perf_counter()
    jobs = [(s, panel[s].dropna(), origins_by_symbol[s]) for s in symbols]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for chunk in pool.map(stock_errors, jobs) for r in chunk]
    stat_seconds = time.perf_counter() - started

    nhits_info = None
    if args.nhits:
        for country in ("US", "India"):
            members = [s for s in symbols if country_of(s) == country]
            sub = panel[members].dropna(how="all")
            origins = origin_positions(sub.dropna().index, args.origins)
            nhits_rows, fits, nf = nhits_errors(sub.ffill(limit=3), origins)
            rows += nhits_rows
            nhits_info = (nhits_info or {"fit_seconds": []})
            nhits_info["fit_seconds"] += fits
            artifact = RESULTS.parent.parent / "artifacts/models" / f"nhits-global-{snapshot.manifest()['end']}-{country}"
            nf.save(path=str(artifact), overwrite=True)
            nhits_info[f"artifact_{country}"] = str(artifact.relative_to(RESULTS.parent.parent))

    frame = pd.DataFrame(rows)
    sectors = sector_of()
    frame["sector"] = frame["symbol"].map(sectors)
    frame["country"] = frame["symbol"].map(country_of)
    ok = frame[~frame["failed"]].copy()
    ok["error"] = ok["forecast"] - ok["actual"]
    ok["scaled_abs_error"] = ok["error"].abs() / ok["scale"]
    ok["ape"] = (ok["error"].abs() / ok["actual"]) * 100
    RESULTS.mkdir(parents=True, exist_ok=True)
    ok.drop(columns=["failed"]).to_parquet(RESULTS / "forecast_errors.parquet", index=False)

    meta = {"snapshot_end": snapshot.manifest()["end"], "symbols": symbols, "origins": args.origins,
            "train_days": TRAIN_DAYS, "step": STEP, "horizons": list(HORIZONS),
            "failed_fits": frame[frame["failed"]].groupby("model").size().to_dict(),
            "statistical_seconds": round(stat_seconds, 1), "nhits": nhits_info,
            "nhits_config": {"input_size": 120, "max_steps": 300, "scaler": "robust", "target": "log price",
                             "seed": SEED, "global": True} if args.nhits else None}
    (RESULTS / "forecast_run.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "symbols"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
