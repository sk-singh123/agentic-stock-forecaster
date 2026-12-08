"""
Hyperparameter search for the networks and RL agents, using only data from before the locked test period.

Networks: each candidate forecasts the 12 development dates in both markets. Its score is the error divided by
naive's, averaged over the four horizons, so below 1 beats naive.
RL: each candidate trains to the end of 2020, keeps its best checkpoint on 2021, and is scored by its Sharpe ratio
after costs from 2022 to the last session before the test. Two seeds in each market.

The settings used before any tuning are always candidate 0. The winners go in config/models.toml by hand.

    python -m research.tune [--candidates 20] [--rl-candidates 10]
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import pandas as pd

from research.forecast_study import DEV_ORIGINS, HORIZONS, MAX_H, RESULTS, TEST_ORIGINS, market_frames, origin_positions, score

NETWORKS = ("cnn_lstm", "gnn_lstm")
NET_SPACE = {"window": (20, 40, 60), "hidden": (12, 24, 48), "dropout": (0.1, 0.2, 0.4), "lr": (5e-4, 1e-3, 2e-3, 5e-3),
             "weight_decay": (1e-3, 1e-2, 1e-1), "val_fraction": (0.15, 0.25), "patience": (4, 8)}
RL_SPACE = {"ppo": {"lr": (1e-4, 3e-4, 1e-3), "gamma": (0.9, 0.97, 0.99), "hidden": (16, 32, 64), "ent_coef": (0.0, 0.005, 0.02),
                    "episode_steps": (26, 52)},
            "dqn": {"lr": (1e-4, 3e-4, 1e-3), "gamma": (0.9, 0.97, 0.99), "hidden": (16, 32, 64), "exploration_fraction": (0.2, 0.4, 0.6),
                    "episode_steps": (26, 52)}}
RL_SEEDS = (7, 17)
RL_TRAIN_END, RL_CHECKPOINT, RL_SCORE_START = "2020-12-31", ("2021-01-01", "2021-12-31"), "2022-01-01"


def candidates(space: dict, n: int, seed: int) -> list[dict]:
    """{} (the untuned defaults), then n - 1 different random draws."""
    rng, out = np.random.default_rng(seed), [{}]
    while len(out) < n:
        draw = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        if draw not in out:
            out.append(draw)
    return out


def before_test(frames: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], list[int]]:
    """The frames with every row from the first test forecast onward removed, and the development positions."""
    n = len(next(iter(frames.values())))
    positions = origin_positions(n, DEV_ORIGINS + TEST_ORIGINS)
    first_test = positions[DEV_ORIGINS]
    dev = positions[:DEV_ORIGINS]
    assert max(dev) + MAX_H < first_test
    return {s: f.iloc[:first_test] for s, f in frames.items()}, dev


def score_network(job) -> dict:
    name, number, params = job
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    from forecasting import registry
    started, rows, kept = time.perf_counter(), [], []
    for country in ("US", "India"):
        frames, positions = before_test(market_frames(country, 12))
        logp = {s: np.log(f["adj_close"].to_numpy()) for s, f in frames.items()}
        for t in positions:
            model = registry.model_class(name)(**params)
            for s, result in model.fit_panel({s: f.iloc[:t + 1] for s, f in frames.items()}).predict_all(MAX_H).items():
                rows += score(result, logp[s], t)
            kept.append(result.params["best_epoch"])
    table = pd.DataFrame(rows)
    table["model_error"] = (table["actual"] - table["forecast"]).abs() / table["scale"]
    table["naive_error"] = table["actual"].abs() / table["scale"]
    means = table.groupby("h")[["model_error", "naive_error"]].mean()
    ratio = means["model_error"] / means["naive_error"]
    return {"model": name, "candidate": number, "params": params, "score": float(ratio.mean()),
            "by_horizon": {str(h): float(ratio[h]) for h in HORIZONS}, "stayed_naive": float(np.mean(np.array(kept) == 0)),
            "seconds": round(time.perf_counter() - started, 1)}


def score_rl(job) -> dict:
    name, number, params = job
    warnings.filterwarnings("ignore")
    from research.portfolio_backtest import RISK_FREE, simulate
    from research.stats import excess, sharpe
    from research.strategy_study import CAP, COST
    from rl.agents import RLConfig, run_policy, train
    started, values = time.perf_counter(), {}
    for country in ("US", "India"):
        frames, _ = before_test(market_frames(country, 12))
        prices = pd.DataFrame({s: f["adj_close"] for s, f in frames.items()})
        rf = RISK_FREE[country]
        with_cash = prices.assign(CASH=(1 + rf / 252) ** np.arange(len(prices)))
        args = {"risk_free": rf, "cost_bps": COST, "max_weight": CAP}
        for seed in RL_SEEDS:
            model = train(name, prices, (prices.index[0], RL_TRAIN_END), RL_CHECKPOINT, seed=seed, config=RLConfig(**params), **args)
            picks = run_policy(model, prices, (RL_SCORE_START, prices.index[-1]), discrete=name == "dqn", **args)
            plan = {prices.index[prices.index.get_loc(d) + 1]: w for d, w in picks.items()}
            values[f"{country} seed {seed}"] = sharpe(excess(simulate(with_cash, plan, list(plan), COST)["returns"].to_numpy(), rf))
    return {"model": name, "candidate": number, "params": params, "score": float(np.mean(list(values.values()))), "sharpes": values,
            "seconds": round(time.perf_counter() - started, 1)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--rl-candidates", type=int, default=10)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    jobs = [(score_network, (n, i, p)) for n in NETWORKS for i, p in enumerate(candidates(NET_SPACE, args.candidates, seed=11))]
    jobs += [(score_rl, (n, i, p)) for n, space in RL_SPACE.items() for i, p in enumerate(candidates(space, args.rl_candidates, seed=11))]
    started, results = time.perf_counter(), []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for future in as_completed([pool.submit(f, job) for f, job in jobs]):
            results.append(future.result())
            r = results[-1]
            print(f"{r['model']} #{r['candidate']}: {r['score']:.4f} ({r['seconds']:.0f} s) {r['params']}", flush=True)
            write(results, started)
    return 0


def write(results: list[dict], started: float) -> None:
    out = {"seconds": round(time.perf_counter() - started, 1), "models": {}}
    for name in (*NETWORKS, *RL_SPACE):
        runs = [r for r in results if r["model"] == name]
        # Networks: lower error is better. RL: higher Sharpe is better.
        runs.sort(key=lambda r: r["score"] if name in NETWORKS else -r["score"])
        default = next((r for r in runs if r["candidate"] == 0), None)
        if runs and default:
            out["models"][name] = {"best": runs[0], "untuned": default, "all": runs}
    (RESULTS / "tuning.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
