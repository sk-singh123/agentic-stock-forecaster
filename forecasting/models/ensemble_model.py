"""
Ensemble forecaster: combines naive, drift, ARIMA, exponential smoothing,
and the Theta method via inverse-validation-error weighting.

Why this tends to be more accurate than any single model: each base model
has different failure modes (naive ignores trend entirely, drift
over-extrapolates it, ARIMA can overfit noise, ETS assumes smooth
trend/level dynamics, Theta assumes its decomposition-and-recombination
structure fits the series) — weighting by how well each did on a held-out
slice of the training data and combining them smooths out any single
model's blind spot. This is standard forecasting practice, not a novel
technique — the value here is applying it correctly.

NHITS is deliberately excluded from the ensemble: it's slow enough that
including it would make every ensemble fit pay NHITS's training cost too,
and it already competes as its own standalone entry in DEFAULT_MODELS.
"""

import numpy as np
import pandas as pd

from forecasting.models.arima_model import ARIMAForecaster
from forecasting.models.ets_model import ExponentialSmoothingForecaster
from forecasting.models.naive import DriftForecaster, NaiveForecaster
from forecasting.models.theta_model import ThetaForecaster

_SUBMODEL_FACTORIES = {
    "naive": lambda: NaiveForecaster(),
    "drift": lambda: DriftForecaster(),
    "arima": lambda: ARIMAForecaster(),
    "ets": lambda: ExponentialSmoothingForecaster(),
    "theta": lambda: ThetaForecaster(),
}


class EnsembleForecaster:
    name = "ensemble"

    def __init__(self, validation_size: int = 10):
        self.validation_size = validation_size
        self._weights: dict[str, float] = {}
        self._fitted_models: dict[str, object] = {}

    def fit(self, train: pd.Series) -> "EnsembleForecaster":
        # Internal holdout split used ONLY to weigh sub-models — separate from
        # and much smaller than ForecastingEngine's own backtest split.
        if len(train) > self.validation_size * 3:
            fit_train, val = train.iloc[: -self.validation_size], train.iloc[-self.validation_size :]
        else:
            fit_train, val = train, None  # not enough data to validate -> equal weights below

        errors: dict[str, float] = {}
        for name, factory in _SUBMODEL_FACTORIES.items():
            try:
                model = factory().fit(fit_train)
                if val is not None:
                    pred = model.predict(len(val))
                    pred = pred[0] if isinstance(pred, tuple) else pred
                    errors[name] = float(np.mean(np.abs(val.to_numpy() - np.asarray(pred))))
                else:
                    errors[name] = 1.0
            except Exception:
                continue  # a sub-model that fails to fit is simply excluded, not fatal to the ensemble

        if not errors:
            raise RuntimeError("no sub-model could be fit for the ensemble")

        # Inverse-error weights, normalized to sum to 1. Epsilon avoids
        # division by zero for a sub-model with a (suspiciously) perfect fit.
        inverse = {name: 1.0 / (err + 1e-6) for name, err in errors.items()}
        total = sum(inverse.values())
        self._weights = {name: w / total for name, w in inverse.items()}

        # Refit every weighted sub-model on the FULL training series (not
        # just fit_train) for the actual forecast — the holdout split above
        # was only for weighting; throwing that data away for the real
        # forecast would needlessly hurt accuracy.
        self._fitted_models = {name: _SUBMODEL_FACTORIES[name]().fit(train) for name in self._weights}
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if not self._fitted_models:
            raise RuntimeError("call fit() before predict()")
        combined = np.zeros(horizon)
        for name, model in self._fitted_models.items():
            pred = model.predict(horizon)
            pred = pred[0] if isinstance(pred, tuple) else pred
            combined += self._weights[name] * np.asarray(pred)
        return combined