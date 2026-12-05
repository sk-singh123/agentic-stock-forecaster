"""
Classical statistical forecaster: ARIMA via statsmodels, with automatic
order selection.

Fine-tuning applied here, two layers:
  1. Differencing order `d` is chosen via the Augmented Dickey-Fuller
     stationarity test, not assumed to always be 1. Blindly differencing
     once is a common shortcut, but a series that's already stationary
     (d=0) gets needlessly distorted by it, and a strongly trending one
     may need d=2 to actually stabilize — testing for it directly is more
     principled than guessing.
  2. With d fixed by the test above, a small (p, q) grid is searched and
     the lowest-AIC combination is kept — the same idea as before, just
     no longer wasting search budget on differencing orders that a quick
     statistical test already tells us are wrong.
"""

import numpy as np
import pandas as pd


class ARIMAForecaster:
    name = "arima"

    #: (p, q) pairs searched at whatever differencing order the ADF test selects.
    CANDIDATE_PQ: list[tuple[int, int]] = [(1, 1), (2, 2), (0, 1), (1, 0), (2, 1), (1, 2)]

    def __init__(self, order: tuple[int, int, int] | None = None):
        """
        order=None (the default, and what DEFAULT_MODELS uses) auto-selects
        d via a stationarity test and (p, q) via AIC. Pass an explicit
        order to skip all of that — useful for tests needing a
        deterministic single fit, or a known-good order for a series.
        """
        self.order = order
        self.best_order: tuple[int, int, int] | None = order
        self.differencing_order: int | None = None
        self._fitted = None

    @staticmethod
    def select_differencing_order(values: np.ndarray, max_d: int = 2, alpha: float = 0.05) -> int:
        """
        Augmented Dickey-Fuller test: keep differencing until the null
        hypothesis of a unit root (non-stationarity) is rejected at the
        given significance level, or max_d is reached. Returns the
        smallest d that achieves stationarity.
        """
        from statsmodels.tsa.stattools import adfuller

        series = values.copy()
        for d in range(max_d + 1):
            if len(series) < 10:
                return d  # too few points left to test meaningfully — stop here
            try:
                p_value = adfuller(series, autolag="AIC")[1]
            except Exception:
                return d  # ADF itself failed (e.g. a degenerate series) — stop here, don't crash the fit
            if p_value < alpha:
                return d
            series = np.diff(series)
        return max_d

    def fit(self, train: pd.Series) -> "ARIMAForecaster":
        from statsmodels.tsa.arima.model import ARIMA

        if self.order is not None:
            self._fitted = ARIMA(train.to_numpy(), order=self.order).fit()
            self.best_order = self.order
            self.differencing_order = self.order[1]
            return self

        d = self.select_differencing_order(train.to_numpy())
        self.differencing_order = d

        best_aic = float("inf")
        best_fitted = None
        best_order = None
        for p, q in self.CANDIDATE_PQ:
            candidate = (p, d, q)
            try:
                fitted = ARIMA(train.to_numpy(), order=candidate).fit()
            except Exception:
                continue  # some (p, q) combinations fail to converge — skip, don't crash the whole fit
            if fitted.aic < best_aic:
                best_aic, best_fitted, best_order = fitted.aic, fitted, candidate

        if best_fitted is None:
            # Every candidate failed to converge — fall back to the simplest
            # possible order at the chosen d, rather than raising.
            best_fitted = ARIMA(train.to_numpy(), order=(0, d, 0)).fit()
            best_order = (0, d, 0)

        self._fitted = best_fitted
        self.best_order = best_order
        return self

    def predict(self, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (point_forecast, lower_95, upper_95)."""
        if self._fitted is None:
            raise RuntimeError("call fit() before predict()")
        forecast_result = self._fitted.get_forecast(steps=horizon)
        mean = np.asarray(forecast_result.predicted_mean)
        ci = np.asarray(forecast_result.conf_int(alpha=0.05))
        return mean, ci[:, 0], ci[:, 1]