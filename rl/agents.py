"""Train PPO and DQN on an early period, keep the checkpoint that does best on a later one, then run it untouched."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from forecasting.models.base import ModelUnavailable
from rl.env import PortfolioEnv

ALGORITHMS = ("ppo", "dqn")


@dataclass(frozen=True)
class RLConfig:
    timesteps: int = 60_000
    episode_steps: int = 52      # a year of weekly decisions
    eval_every: int = 5_000
    hidden: int = 32
    lr: float = 3e-4
    gamma: float = 0.97
    ent_coef: float = 0.005              # PPO only
    exploration_fraction: float = 0.4    # DQN only


def _require():
    try:
        import stable_baselines3
        import torch
    except ImportError as exc:
        raise ModelUnavailable("RL needs stable-baselines3 and PyTorch (pip install -r requirements.txt)") from exc
    torch.set_num_threads(1)  # the networks are tiny; threads only add overhead
    return stable_baselines3


def train(algorithm: str, prices: pd.DataFrame, train_period, val_period, seed: int = 7,
          config: RLConfig = RLConfig(), **env_args):
    """Returns the trained model. Only rows up to the end of `val_period` are ever passed to an environment."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}")
    sb3 = _require()
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.monitor import Monitor

    discrete = algorithm == "dqn"
    visible = prices.loc[:val_period[1]]
    fit_env = Monitor(PortfolioEnv(visible.loc[:train_period[1]], *train_period, discrete=discrete,
                                   episode_steps=config.episode_steps, **env_args))
    val_env = Monitor(PortfolioEnv(visible, *val_period, discrete=discrete, **env_args))
    policy = {"net_arch": [config.hidden, config.hidden]}
    if algorithm == "ppo":
        model = sb3.PPO("MlpPolicy", fit_env, n_steps=520, batch_size=130, n_epochs=5, gamma=config.gamma,
                        ent_coef=config.ent_coef, learning_rate=config.lr, policy_kwargs=policy, seed=seed, device="cpu")
    else:
        model = sb3.DQN("MlpPolicy", fit_env, buffer_size=20_000, learning_starts=1_000, batch_size=64,
                        gamma=config.gamma, learning_rate=config.lr, exploration_fraction=config.exploration_fraction, target_update_interval=1_000,
                        policy_kwargs=policy, seed=seed, device="cpu")
    with tempfile.TemporaryDirectory() as folder:
        callback = EvalCallback(val_env, best_model_save_path=folder, eval_freq=config.eval_every, n_eval_episodes=1,
                                deterministic=True, verbose=0)
        model.learn(config.timesteps, callback=callback)
        best = Path(folder) / "best_model.zip"
        if best.exists():
            model = type(model).load(best, device="cpu")
    return model


def run_policy(model, prices: pd.DataFrame, period, discrete: bool, **env_args) -> dict[pd.Timestamp, pd.Series]:
    """Target weights (stocks plus CASH) the policy picks at each decision close in `period`."""
    env = PortfolioEnv(prices, *period, discrete=discrete, **env_args)
    obs, _ = env.reset(seed=0)
    out, done = {}, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(action)
        out[info["date"]] = pd.Series(info["target"], index=[*prices.columns, "CASH"])
    return out
