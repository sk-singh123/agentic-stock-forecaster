"""
Exponential Smoothing (Holt's linear trend, damped) forecaster.

A classical alternative to ARIMA: models level + trend directly rather
than through autoregressive/moving-average terms. Damped trend is
deliberate — a plain linear trend model extrapolates whatever trend it
last saw indefinitely into the future, which is a common failure mode on
volatile price series (a strong recent rally doesn't mean +N% forever).
Damping pulls the trend toward flat over the forecast horizon instead.

No confidence intervals here without a separate simulation step
(statsmodels doesn't provide them out of the box for this model the way
ARIMA's get_forecast() does) — predict() returns a plain array, same
shape as naive/drift, which ForecastingEngine already handles correctly
(no lower/upper bound, not an error).
"""

import numpy as np
import pandas as pd


class ExponentialSmoothingForecaster:
    name = "ets"

    def fit(self, train: pd.Series) -> "ExponentialSmoothingForecaster":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        self._fitted = ExponentialSmoothing(
            train.to_numpy(), trend="add", damped_trend=True, initialization_method="estimated"
        ).fit()
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if not hasattr(self, "_fitted"):
            raise RuntimeError("call fit() before predict()")
        return np.asarray(self._fitted.forecast(horizon))