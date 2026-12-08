"""
ARMA(p, q) with a constant, on daily log returns. This is ARIMA(p, 1, q) with drift on log price.

The order is the lowest-AIC pair on the training window, and nothing after it. The search uses quick
Hannan-Rissanen estimates; the chosen order is then fitted by maximum likelihood. Intervals are the
model's own: the variance of an h-step cumulative return is sigma^2 * sum over j<h of
(psi_0 + ... + psi_j)^2, where psi are the MA(infinity) weights.
"""

import warnings

import numpy as np

from forecasting.models.base import BaseForecaster, ForecastResult, log_returns, normal_interval


class ARIMAForecaster(BaseForecaster):
    name = "arima"
    target = "return"
    CANDIDATES = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2)]

    def __init__(self, order: tuple[int, int] | None = None, seed: int = 7):
        super().__init__(seed)
        self.order = order

    def _fit(self, history, **kwargs):
        from statsmodels.tsa.arima.model import ARIMA

        r = log_returns(history) * 100  # percent returns keep the optimizer well scaled
        self.best_order, self._fitted = (0, 0), None
        self._mean, self._sigma = float(r.mean()), float(r.std())
        if self._sigma < 1e-9:  # a flat series has nothing to estimate
            return
        self.best_order = self.order if self.order is not None else self._pick_order(r - self._mean)
        if self.best_order == (0, 0):  # white noise: the sample mean and deviation are the fit
            return
        p, q = self.best_order
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                self._fitted = ARIMA(r, order=(p, 0, q), trend="c").fit()
            except Exception:  # noqa: BLE001 - fall back to the mean, as for white noise
                self.best_order = (0, 0)

    def _pick_order(self, x: np.ndarray) -> tuple[int, int]:
        from statsmodels.tsa.arima.estimators.hannan_rissanen import hannan_rissanen
        from statsmodels.tsa.innovations.arma_innovations import arma_loglike

        n = len(x)
        aic = {(0, 0): n * (np.log(2 * np.pi * x.var()) + 1) + 4}
        for p, q in self.CANDIDATES:
            if p + q == 0:
                continue
            try:
                estimate, _ = hannan_rissanen(x, ar_order=p, ma_order=q, demean=False)
                if estimate.is_stationary and estimate.is_invertible:
                    loglike = arma_loglike(x, ar_params=estimate.ar_params if p else None,
                                           ma_params=estimate.ma_params if q else None, sigma2=estimate.sigma2)
                    aic[p, q] = -2 * loglike + 2 * (p + q + 2)
            except Exception:  # noqa: BLE001 - an order that can't be estimated is simply not a candidate
                continue
        return min((k for k in aic if np.isfinite(aic[k])), key=aic.get, default=(0, 0))

    def _predict(self, horizon, n_paths=None):
        if self._fitted is None:
            steps = np.full(horizon, self._mean)
            psi, sigma = np.r_[1.0, np.zeros(horizon - 1)], self._sigma
        else:
            from statsmodels.tsa.arima_process import arma2ma
            steps = np.asarray(self._fitted.forecast(horizon))
            psi = arma2ma(np.r_[1, -self._fitted.arparams], np.r_[1, self._fitted.maparams], lags=horizon)
            sigma = float(np.sqrt(self._fitted.params[-1]))
        point = np.cumsum(steps) / 100
        sd = sigma / 100 * np.sqrt(np.cumsum(np.cumsum(psi) ** 2))
        lower, upper = normal_interval(point, sd)
        return ForecastResult(self.name, self.target, point, lower, upper, sd=sd,
                              params={"order": [self.best_order[0], 1, self.best_order[1]]})
