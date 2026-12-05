"""
Theta method forecaster.

Deceptively simple (it decomposes the series into "theta lines" and
recombines them) but a genuinely strong performer — it won the M3
forecasting competition, one of the most-cited benchmarks in the field,
outperforming far more complex methods on average across thousands of
real series. Cheap to fit, so it's an easy addition to the model roster.

deseasonalize=False, period=1: Theta's default behavior tries to detect
and remove seasonality first. Daily stock prices don't have a clean,
reliable seasonal period worth assuming (unlike, say, monthly retail
sales) — explicitly disabling this is a deliberate choice, not a missed
setting.
"""

import numpy as np
import pandas as pd


class ThetaForecaster:
    name = "theta"

    def fit(self, train: pd.Series) -> "ThetaForecaster":
        from statsmodels.tsa.forecasting.theta import ThetaModel

        self._fitted = ThetaModel(train.to_numpy(), period=1, deseasonalize=False).fit()
        return self

    def predict(self, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (point_forecast, lower_95, upper_95)."""
        if not hasattr(self, "_fitted"):
            raise RuntimeError("call fit() before predict()")
        mean = np.asarray(self._fitted.forecast(steps=horizon))
        ci = self._fitted.prediction_intervals(steps=horizon, alpha=0.05)
        return mean, ci["lower"].to_numpy(), ci["upper"].to_numpy()