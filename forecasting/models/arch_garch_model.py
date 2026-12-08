"""
Volatility models: ARCH(q), GARCH(1,1), EGARCH(1,1) and GJR-GARCH(1,1) with Student-t innovations
(the `arch` package), plus the two baselines they have to beat: rolling standard deviation and EWMA.

point[h-1] is the expected variance of the h-th daily log return, so the variance of the total
return over h sessions is the sum of the first h. None of these says anything about direction.
"""

import warnings

import numpy as np
from scipy.stats import t as student_t

from forecasting.models.base import BaseForecaster, ForecastResult, log_returns, sample_interval


class _ArchFamily(BaseForecaster):
    target = "volatility"
    min_history = 250
    spec: dict = {}

    def __init__(self, dist: str = "t", seed: int = 7, simulations: int = 1000):
        super().__init__(seed)
        self.dist = dist
        self.simulations = simulations

    def _candidates(self):
        return [self.spec]

    def _fit(self, history, **kwargs):
        from arch import arch_model

        r = log_returns(history) * 100  # `arch` is numerically happiest in percent
        if r.std() < 1e-6:
            raise ValueError("no price variation to model")
        best = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for spec in self._candidates():
                fitted = arch_model(r, mean="Constant", dist=self.dist, rescale=False, **spec).fit(disp="off")
                if np.isfinite(fitted.aic) and (best is None or fitted.aic < best[0].aic):
                    best = fitted, spec
        if best is None:
            raise ValueError(f"{self.name} did not converge")
        self._fitted, self._used = best
        self.conditional_volatility = np.asarray(self._fitted.conditional_volatility) / 100

    def _simulate(self, horizon: int, n_paths: int):
        """arch's own simulator takes its shocks from an unseeded generator, so pass it seeded ones."""
        rng = np.random.default_rng(self.seed)
        nu = self._fitted.params.get("nu")

        def shocks(size):  # unit variance; the inverse CDF keeps draws a smooth function of the fitted nu
            if nu is None:
                return rng.standard_normal(size)
            return student_t.ppf(rng.uniform(size=size), nu) * np.sqrt((nu - 2) / nu)

        return self._fitted.forecast(horizon=horizon, method="simulation", simulations=n_paths, reindex=False, rng=shocks)

    def _predict(self, horizon, n_paths=None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            simulated = self._simulate(horizon, n_paths or self.simulations)
            # EGARCH has no closed form past one step; the others do, and it has no sampling noise.
            analytic = horizon == 1 or self._used["vol"] != "EGARCH"
            forecast = self._fitted.forecast(horizon=horizon, reindex=False) if analytic else None
        paths = simulated.simulations.residual_variances[-1] / 1e4
        if analytic:
            point = forecast.variance.to_numpy()[-1] / 1e4
        else:
            # EGARCH works in logs, so on a short or turbulent history a few paths can explode to infinity
            # and take the average with them. Cap them far above anything in the sample.
            cap = 100 * np.max(self.conditional_volatility) ** 2
            paths = np.minimum(np.nan_to_num(paths, nan=cap, posinf=cap), cap)
            point = paths.mean(axis=0)
        lower, upper = sample_interval(paths)
        coefficients = {k: round(float(v), 5) for k, v in self._fitted.params.items()}
        return ForecastResult(self.name, self.target, point, lower, upper,
                              params={**self._used, "dist": self.dist, "coefficients": coefficients,
                                      "conditional_volatility": float(self.conditional_volatility[-1])})

    def simulate_returns(self, horizon: int, n_paths: int) -> np.ndarray:
        """(n_paths, horizon) simulated daily log returns around zero mean, for the Monte Carlo model."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self._simulate(horizon, n_paths).simulations.residuals[-1] / 100


class ARCHForecaster(_ArchFamily):
    """ARCH(q), with q chosen by AIC from 1 to 5 on the training window."""
    name = "arch"
    spec = {"vol": "ARCH", "p": 1}

    def _candidates(self):
        return [{"vol": "ARCH", "p": q} for q in range(1, 6)]


class GARCHForecaster(_ArchFamily):
    name = "garch"
    spec = {"vol": "GARCH", "p": 1, "o": 0, "q": 1}


class EGARCHForecaster(_ArchFamily):
    """EGARCH(1,1) with the leverage term: bad news can raise volatility more than good news."""
    name = "egarch"
    spec = {"vol": "EGARCH", "p": 1, "o": 1, "q": 1}


class GJRGARCHForecaster(_ArchFamily):
    name = "gjr_garch"
    spec = {"vol": "GARCH", "p": 1, "o": 1, "q": 1}


class RollingStdForecaster(BaseForecaster):
    """Baseline: the last `window` days' variance, held flat."""
    name = "rolling_std"
    target = "volatility"

    def __init__(self, window: int = 60, seed: int = 7):
        super().__init__(seed)
        self.window = window

    def _fit(self, history, **kwargs):
        r = log_returns(history)[-self.window:]
        self.variance, self._n = float(np.var(r, ddof=1)), len(r)

    def _predict(self, horizon, n_paths=None):
        from scipy.stats import chi2
        band = {k: [self.variance * (self._n - 1) / chi2.ppf(q, self._n - 1) for q in (0.5 + k / 200, 0.5 - k / 200)]
                for k in (80, 95)}
        return ForecastResult(self.name, self.target, np.full(horizon, self.variance),
                              {k: np.full(horizon, v[0]) for k, v in band.items()},
                              {k: np.full(horizon, v[1]) for k, v in band.items()}, params={"window": self.window})


class EWMAForecaster(BaseForecaster):
    """Baseline: RiskMetrics exponentially weighted variance, held flat."""
    name = "ewma"
    target = "volatility"

    def __init__(self, decay: float = 0.94, seed: int = 7):
        super().__init__(seed)
        self.decay = decay

    def _fit(self, history, **kwargs):
        r2 = log_returns(history) ** 2
        weights = self.decay ** np.arange(len(r2))[::-1]
        self.variance = float(weights @ r2 / weights.sum())

    def _predict(self, horizon, n_paths=None):
        return ForecastResult(self.name, self.target, np.full(horizon, self.variance), params={"decay": self.decay})
