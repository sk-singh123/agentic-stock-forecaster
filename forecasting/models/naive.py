"""
Dependency-free baseline forecasters. Every real model (ARIMA, NHITS) must
be compared against these — if a fancier model can't beat "predict no
change," it isn't adding value.
"""

import numpy as np
import pandas as pd


class NaiveForecaster:
    """Predicts the last observed value repeated for the entire horizon."""

    name = "naive"

    def fit(self, train: pd.Series) -> "NaiveForecaster":
        self._last_value = float(train.iloc[-1])
        return self

    def predict(self, horizon: int) -> np.ndarray:
        return np.full(horizon, self._last_value)


class DriftForecaster:
    """Extrapolates the average daily change observed in the training series."""

    name = "drift"

    def fit(self, train: pd.Series) -> "DriftForecaster":
        self._last_value = float(train.iloc[-1])
        n = len(train)
        self._drift = float((train.iloc[-1] - train.iloc[0]) / (n - 1)) if n > 1 else 0.0
        return self

    def predict(self, horizon: int) -> np.ndarray:
        steps = np.arange(1, horizon + 1)
        return self._last_value + self._drift * steps