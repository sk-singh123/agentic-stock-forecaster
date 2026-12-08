"""
Portfolio allocation as a gymnasium environment.

Each step the agent sees the close of session t and picks target weights. They trade at the close
of t+1 (so it never trades on a price it has just seen), pay commission and slippage on every unit
traded, and are held, drifting with prices, until the next trade `step_days` later.

  state    per stock: 5, 20 and 60-day returns in units of its own volatility, the 20/60-day
           volatility ratio, 60-day volatility, and its current weight; plus the cash weight
  action   PPO: one score per stock and for cash, turned into long-only weights by a softmax
           DQN: one of five ready-made portfolios (TEMPLATES)
  reward   100 x (excess return after costs - half x risk_aversion x its square - turnover penalty)

Every feature is scaled by that stock's own trailing volatility, so no statistic of the validation
or test period is ever needed to normalize the state.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd

from portfolio.optimizer import ledoit_wolf_covariance, min_variance

TRADING_DAYS = 252
LOOKBACK = 252       # sessions needed before the first decision
TEMPLATES = ("cash", "equal_weight", "min_variance", "inverse_volatility", "momentum_top_third")


def template_weights(prices: pd.DataFrame, cap: float) -> np.ndarray:
    """(5, stocks) weights of each ready-made portfolio, from `prices` up to and including its last row."""
    n = prices.shape[1]
    returns = np.log(prices.iloc[-LOOKBACK:]).diff().dropna()
    out = np.zeros((len(TEMPLATES), n))
    out[1] = 1 / n
    out[2] = min_variance(ledoit_wolf_covariance(returns), max_weight=max(cap, 1 / n)).to_numpy()
    inverse = 1 / returns.std().to_numpy()
    out[3] = inverse / inverse.sum()
    momentum = np.log(prices.iloc[-22].to_numpy() / prices.iloc[-LOOKBACK].to_numpy())
    winners = np.argsort(-momentum)[:max(1, n // 3)]
    out[4, winners] = 1 / len(winners)
    return out


class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, prices: pd.DataFrame, start, end, discrete: bool = False, risk_free: float = 0.04,
                 cost_bps: float = 15.0, step_days: int = 5, risk_aversion: float = 3.0, turnover_penalty: float = 5e-4,
                 max_weight: float = 0.30, episode_steps: int | None = None):
        """`episode_steps` set: random-start episodes for training. None: one pass from start to end."""
        super().__init__()
        if prices.isna().any().any():
            raise ValueError("prices must be complete")
        self.prices, self.n = prices, prices.shape[1]
        self.simple = prices.pct_change().fillna(0.0).to_numpy()
        self.discrete, self.step_days, self.episode_steps = discrete, step_days, episode_steps
        self.cost, self.risk_aversion, self.penalty = cost_bps / 1e4, risk_aversion, turnover_penalty
        self.cash_daily = risk_free / TRADING_DAYS
        self.cap = max_weight
        dates = prices.index
        self.first = max(LOOKBACK, dates.searchsorted(pd.Timestamp(start)))
        # A decision at t needs sessions up to t + 1 + step_days.
        self.last = dates.searchsorted(pd.Timestamp(end), side="right") - 2 - step_days
        if self.last <= self.first:
            raise ValueError(f"no room for a decision between {start} and {end}")
        self.market_state = self._market_state()
        self._templates: dict[int, np.ndarray] = {}
        size = self.market_state.shape[1] + self.n + 1
        self.observation_space = gym.spaces.Box(-10, 10, (size,), np.float32)
        self.action_space = (gym.spaces.Discrete(len(TEMPLATES)) if discrete
                             else gym.spaces.Box(-1, 1, (self.n + 1,), np.float32))

    def _market_state(self) -> np.ndarray:
        r = np.log(self.prices).diff()
        vol60 = r.rolling(60).std()
        parts = [r.rolling(k).sum() / (vol60 * np.sqrt(k)) / 2 for k in (5, 20, 60)]
        parts += [np.log(r.rolling(20).std() / vol60), np.log(vol60 * np.sqrt(TRADING_DAYS) / 0.25)]
        return np.clip(np.nan_to_num(np.concatenate([p.to_numpy() for p in parts], axis=1)), -5, 5).astype(np.float32)

    def target_weights(self, action) -> np.ndarray:
        """Long-only weights, stocks then cash, summing to 1. A stock over the cap gives the excess to cash."""
        if self.discrete:
            if self.t not in self._templates:
                self._templates[self.t] = template_weights(self.prices.iloc[:self.t + 1], self.cap)
            stocks = self._templates[self.t][int(action)]
        else:
            scores = np.exp(3 * np.clip(np.asarray(action, dtype=float), -1, 1))
            stocks = (scores / scores.sum())[:self.n]
        stocks = np.minimum(stocks, self.cap)
        return np.r_[stocks, 1 - stocks.sum()]

    def _obs(self):
        return np.concatenate([self.market_state[self.t], self.weights]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.episode_steps:
            latest = max(self.first, self.last - self.episode_steps * self.step_days)
            self.t = int(self.np_random.integers(self.first, latest + 1))
            self.stop = min(self.last, self.t + (self.episode_steps - 1) * self.step_days)
        else:
            self.t, self.stop = self.first, self.last
        self.weights = np.r_[np.zeros(self.n), 1.0]
        return self._obs(), {}

    def step(self, action):
        target = self.target_weights(action)
        trade = self.t + 1
        traded = float(np.abs(target[:self.n] - self.weights[:self.n]).sum())
        value, weights = 1.0 - traded * self.cost, target
        for day in range(trade + 1, trade + 1 + self.step_days):
            growth = weights * np.r_[1 + self.simple[day], 1 + self.cash_daily]
            value *= growth.sum()
            weights = growth / growth.sum()
        excess = value - (1 + self.cash_daily) ** self.step_days
        reward = 100 * (excess - 0.5 * self.risk_aversion * excess ** 2 - self.penalty * traded / 2)
        info = {"date": self.prices.index[self.t], "target": target, "turnover": traded / 2, "net_return": value - 1}
        done = self.t + self.step_days > self.stop
        self.weights = weights
        if not done:
            self.t += self.step_days
        return self._obs(), float(reward), done, False, info
