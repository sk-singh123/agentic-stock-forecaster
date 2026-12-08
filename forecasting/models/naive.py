"""Naive benchmark: the price stays where it is (zero expected log return).

Every return model has to beat this one. The interval is a driftless random walk whose daily
standard deviation comes from the last `vol_window` returns.
"""

import numpy as np

from forecasting.models.base import BaseForecaster, ForecastResult, log_returns, normal_interval


class NaiveForecaster(BaseForecaster):
    name = "naive"
    target = "return"
    min_history = 3

    def __init__(self, vol_window: int = 250, seed: int = 7):
        super().__init__(seed)
        self.vol_window = vol_window

    def _fit(self, history, **kwargs):
        r = log_returns(history)[-self.vol_window:]
        self.sigma = float(np.sqrt(np.mean(r ** 2)))

    def _predict(self, horizon, n_paths=None):
        point = np.zeros(horizon)
        sd = self.sigma * np.sqrt(np.arange(1, horizon + 1))
        lower, upper = normal_interval(point, sd)
        return ForecastResult(self.name, self.target, point, lower, upper, sd=sd, params={"daily_sigma": self.sigma})
