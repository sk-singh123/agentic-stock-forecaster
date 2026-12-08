"""
One interface for every forecasting model.

Models are grouped by what they forecast, and are only ever compared inside their group:

  return       point[h-1] is the expected log return from the last close to h sessions ahead.
  volatility   point[h-1] is the expected variance of the h-th daily log return.
  price_paths  a simulated distribution of cumulative log returns (Monte Carlo).
  policy       portfolio weights (the RL agents in rl/); never ranked against forecasts.

No model sees or predicts a raw price. Prices are rebuilt as last_price * exp(log return).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

TARGETS = ("return", "volatility", "price_paths", "policy")
LEVELS = (80, 95)
TRADING_DAYS = 252


class ModelUnavailable(RuntimeError):
    """The model can't run here (missing package, light mode, too few stocks). Reported as skipped, not failed."""


@dataclass
class ForecastResult:
    model: str
    target: str
    point: np.ndarray
    lower: dict[int, np.ndarray] = field(default_factory=dict)  # {80: array, 95: array}, same units as point
    upper: dict[int, np.ndarray] = field(default_factory=dict)
    sd: np.ndarray | None = None       # set when the predictive distribution is normal
    samples: np.ndarray | None = None  # (n_paths, horizon) draws, same units as point
    last_price: float | None = None
    params: dict = field(default_factory=dict)
    fit_seconds: float = 0.0

    def __post_init__(self):
        if self.target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}, got {self.target!r}")
        self.point = np.asarray(self.point, dtype=float)
        if not np.isfinite(self.point).all():
            raise ValueError(f"{self.model} produced non-finite forecasts")

    @property
    def horizon(self) -> int:
        return len(self.point)

    def _require_returns(self):
        if self.target not in ("return", "price_paths"):
            raise ValueError(f"{self.model} forecasts {self.target}; it has no price path")

    def prices(self) -> np.ndarray:
        self._require_returns()
        return self.last_price * np.exp(self.point)

    def price_interval(self, level: int = 95) -> tuple[np.ndarray, np.ndarray]:
        self._require_returns()
        return self.last_price * np.exp(self.lower[level]), self.last_price * np.exp(self.upper[level])

    def cumulative_variance(self) -> np.ndarray:
        """Expected variance of the total return over the next 1..H sessions."""
        if self.target != "volatility":
            raise ValueError(f"{self.model} forecasts {self.target}, not volatility")
        return np.cumsum(self.point)

    def annualized_volatility(self, horizon: int | None = None) -> float:
        h = horizon or self.horizon
        return float(np.sqrt(self.cumulative_variance()[h - 1] / h * TRADING_DAYS))


def as_history(history: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Accept a price series or an OHLCV frame; return a clean frame with at least `adj_close`."""
    frame = history.to_frame("adj_close") if isinstance(history, pd.Series) else history
    if "adj_close" not in frame:
        raise ValueError("history needs an adj_close column")
    frame = frame[frame["adj_close"].notna()].sort_index()
    if (frame["adj_close"] <= 0).any() or not np.isfinite(frame["adj_close"]).all():
        raise ValueError("prices must be positive and finite")
    return frame


def log_returns(history: pd.Series | pd.DataFrame) -> np.ndarray:
    return np.diff(np.log(as_history(history)["adj_close"].to_numpy(dtype=float)))


def normal_interval(mean: np.ndarray, sd: np.ndarray):
    z = {level: stats.norm.ppf(0.5 + level / 200) for level in LEVELS}
    return {k: mean - v * sd for k, v in z.items()}, {k: mean + v * sd for k, v in z.items()}


def sample_interval(samples: np.ndarray):
    lower = {k: np.quantile(samples, 0.5 - k / 200, axis=0) for k in LEVELS}
    upper = {k: np.quantile(samples, 0.5 + k / 200, axis=0) for k in LEVELS}
    return lower, upper


class BaseForecaster(ABC):
    name: str
    target: str
    min_history = 60

    def __init__(self, seed: int = 7):
        self.seed = seed
        self.fit_seconds = 0.0
        self._history: pd.DataFrame | None = None

    def fit(self, history: pd.Series | pd.DataFrame, **kwargs) -> "BaseForecaster":
        frame = as_history(history)
        if len(frame) < self.min_history:
            raise ValueError(f"{self.name} needs at least {self.min_history} prices, got {len(frame)}")
        started = time.perf_counter()
        self._fit(frame, **kwargs)
        self._history = frame
        self.fit_seconds = time.perf_counter() - started
        return self

    def predict(self, horizon: int, n_paths: int | None = None) -> ForecastResult:
        if self._history is None:
            raise RuntimeError("call fit() before predict()")
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        result = self._predict(horizon, n_paths)
        result.last_price = self.last_price
        result.fit_seconds = self.fit_seconds
        return result

    @property
    def last_price(self) -> float:
        return float(self._history["adj_close"].iloc[-1])

    @abstractmethod
    def _fit(self, history: pd.DataFrame, **kwargs) -> None: ...

    @abstractmethod
    def _predict(self, horizon: int, n_paths: int | None) -> ForecastResult: ...
