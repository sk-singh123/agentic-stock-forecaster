"""
Monte Carlo price paths: what range of outcomes is plausible, and how bad is the tail.

  mc_gbm        geometric Brownian motion; drift and volatility from the training window.
  mc_gbm_garch  the same drift, with GARCH(1,1)-t simulated shocks instead of constant volatility.
  mc_bootstrap  resampled blocks of the stock's own past returns, so fat tails come from the data.

`samples` holds cumulative log returns, one row per path. Losses are positive fractions of the
starting price. The median path isn't a price prediction: its drift is just the past average.
"""

import numpy as np

from forecasting.models.base import BaseForecaster, ForecastResult, log_returns, sample_interval

DEFAULT_PATHS = 10_000


def risk_measures(cumulative_log_returns: np.ndarray) -> dict[str, float]:
    """Probability of loss, VaR and CVaR at 95% and 99% for one horizon's simulated log returns."""
    loss = 1 - np.exp(np.asarray(cumulative_log_returns))
    out = {"prob_loss": float(np.mean(loss > 0))}
    for level in (95, 99):
        cut = float(np.quantile(loss, level / 100))
        out[f"var_{level}"] = cut
        out[f"cvar_{level}"] = float(loss[loss >= cut].mean())
    return out


class _MonteCarlo(BaseForecaster):
    target = "price_paths"

    def __init__(self, window: int = 750, n_paths: int = DEFAULT_PATHS, seed: int = 7):
        super().__init__(seed)
        self.window = window
        self.n_paths = n_paths

    def _fit(self, history, **kwargs):
        self.returns = log_returns(history)[-self.window:]
        self.mu, self.sigma = float(self.returns.mean()), float(self.returns.std(ddof=1))

    def _daily(self, horizon: int, n_paths: int) -> np.ndarray:
        raise NotImplementedError

    def _predict(self, horizon, n_paths=None):
        samples = np.cumsum(self._daily(horizon, n_paths or self.n_paths), axis=1)
        lower, upper = sample_interval(samples)
        params = {"paths": len(samples), "window": len(self.returns), "daily_mu": self.mu, "daily_sigma": self.sigma,
                  "risk": risk_measures(samples[:, -1]), "risk_1d": risk_measures(samples[:, 0])}
        return ForecastResult(self.name, self.target, np.median(samples, axis=0), lower, upper,
                              samples=samples, params=params)


class GBMForecaster(_MonteCarlo):
    name = "mc_gbm"

    def _daily(self, horizon, n_paths):
        # Antithetic pairs halve the sampling error of the mean at no cost.
        half = np.random.default_rng(self.seed).standard_normal(((n_paths + 1) // 2, horizon))
        return self.mu + self.sigma * np.concatenate([half, -half])[:n_paths]


class GBMGarchForecaster(_MonteCarlo):
    name = "mc_gbm_garch"
    min_history = 250

    def _fit(self, history, **kwargs):
        from forecasting.models.arch_garch_model import GARCHForecaster
        super()._fit(history)
        self._garch = GARCHForecaster(seed=self.seed).fit(history)

    def _daily(self, horizon, n_paths):
        return self.mu + self._garch.simulate_returns(horizon, n_paths)


class BootstrapForecaster(_MonteCarlo):
    name = "mc_bootstrap"

    def __init__(self, block: int = 5, window: int = 750, n_paths: int = DEFAULT_PATHS, seed: int = 7):
        super().__init__(window, n_paths, seed)
        self.block = block

    def _daily(self, horizon, n_paths):
        n = len(self.returns)
        starts = np.random.default_rng(self.seed).integers(0, n, size=(n_paths, -(-horizon // self.block)))
        index = (starts[:, :, None] + np.arange(self.block)).reshape(n_paths, -1)[:, :horizon] % n
        return self.returns[index]
