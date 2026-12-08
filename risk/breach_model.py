"""
Method 1: the probability that tomorrow's portfolio loss is larger than L (2% by default).

A small gradient-boosted classifier on risk/features.py, trained on the past only, with three blocks in
time order and a gap between each: train, then early stopping, then calibration. Scores are rescaled on
the calibration block (isotonic, or Platt) so that "10%" means about one day in ten.

It's always compared with two much simpler models: the same classifier seeing only EWMA volatility, and
the plain historical breach rate. Breaches are rare, so it refuses to train on fewer than 30.

It also gives two event-based VaRs to set against Method 2: the loss whose predicted probability is alpha,
read off classifiers at several thresholds, and a gradient-boosted quantile regression.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from forecasting.models.base import ModelUnavailable
from risk.ewma_evt_var import risk_config

logger = logging.getLogger(__name__)

VOLATILITY_ONLY = ["ewma_vol"]
BUCKETS = (0.01, 0.02, 0.03)          # multiclass: under 1%, 1-2%, 2-3%, over 3% loss
LOSS_GRID = (0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03)


class TooFewBreaches(ModelUnavailable):
    pass


@dataclass(frozen=True)
class BreachConfig:
    loss: float = 0.02
    min_positives: int = 30
    calibration: str = "isotonic"
    gap: int = 5
    early_stopping_fraction: float = 0.15
    calibration_fraction: float = 0.25
    multiclass: bool = False
    seed: int = 7

    def __post_init__(self):
        if self.calibration not in ("isotonic", "platt"):
            raise ValueError("calibration must be 'isotonic' or 'platt'")

    @classmethod
    def load(cls, **overrides) -> "BreachConfig":
        values = {k: v for k, v in risk_config()["breach"].items() if k in cls.__dataclass_fields__}
        return cls(**{**values, **overrides})


def backend() -> str:
    return "lightgbm" if importlib.util.find_spec("lightgbm") else "sklearn"


def _fit_trees(x, y, x_stop, y_stop, seed, n_classes=2, objective=None, alpha=None, engine=None):
    """Small boosted trees, with the number of trees picked on a later block. LightGBM if installed, else scikit-learn."""
    engine = engine or backend()
    if engine == "lightgbm":
        import lightgbm as lgb
        common = dict(n_estimators=400, learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=30,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0, random_state=seed,
                      n_jobs=1, verbose=-1, deterministic=True, force_row_wise=True)
        stop = [lgb.early_stopping(40, verbose=False)]
        if objective == "quantile":
            model = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **common)
            return model.fit(x, y, eval_set=[(x_stop, y_stop)], callbacks=stop)
        model = lgb.LGBMClassifier(class_weight="balanced", **common)
        # Weighted log loss, the thing being trained; AUC on a dozen breaches is too jumpy to stop on.
        return model.fit(x, y, eval_set=[(x_stop, y_stop)], eval_metric="binary_logloss" if n_classes == 2 else "multi_logloss",
                         eval_sample_weight=[_balanced(y, y_stop)], callbacks=stop)
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    common = dict(learning_rate=0.03, max_depth=3, max_leaf_nodes=7, min_samples_leaf=30,
                  l2_regularization=5.0, early_stopping=False, random_state=seed)

    # scikit-learn's own early stopping holds out random rows, which would leak. Pick the size on the later block instead.
    def make(trees):
        if objective == "quantile":
            return HistGradientBoostingRegressor(loss="quantile", quantile=alpha, max_iter=trees, **common)
        return HistGradientBoostingClassifier(class_weight="balanced", max_iter=trees, **common)

    trial = make(200).fit(x, y)
    if objective == "quantile":
        miss = [y_stop - p for p in trial.staged_predict(x_stop)]
        losses = [np.mean(np.maximum(alpha * m, (alpha - 1) * m)) for m in miss]
    else:
        weight, column = _balanced(y, y_stop), np.searchsorted(trial.classes_, y_stop)
        losses = [-np.average(np.log(np.clip(p[np.arange(len(y_stop)), column], 1e-9, 1)), weights=weight)
                  for p in trial.staged_predict_proba(x_stop)]
    return make(int(np.argmin(losses)) + 1).fit(x, y)


def _balanced(y_train, y) -> np.ndarray:
    classes, counts = np.unique(y_train, return_counts=True)
    weight = dict(zip(classes, len(y_train) / (len(classes) * counts)))
    return np.array([weight.get(v, 1.0) for v in y])


def time_blocks(n: int, config: BreachConfig) -> tuple[slice, slice, slice]:
    """Train, early-stopping and calibration rows, in time order, `gap` rows apart."""
    calibration = int(n * config.calibration_fraction)
    stopping = int(n * config.early_stopping_fraction)
    c = n - calibration
    s = c - config.gap - stopping
    t = s - config.gap
    if t < 100:
        raise TooFewBreaches(f"only {n} days of history; too little to train, validate and calibrate on separate blocks")
    return slice(0, t), slice(s, c - config.gap), slice(c, n)


class _Calibrator:
    def __init__(self, kind: str, raw: np.ndarray, y: np.ndarray):
        # Isotonic needs enough breaches to draw a curve through; Platt only fits two numbers.
        self.kind = "platt" if kind == "isotonic" and y.sum() < 10 else kind
        self.low, self.high = 1 / (2 * len(y)), 1 - 1 / (2 * len(y))  # never claim certainty from a finite sample
        if y.sum() == 0:
            raise TooFewBreaches("no breaches in the calibration block")
        if self.kind == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            self._model = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, y)
        else:
            from sklearn.linear_model import LogisticRegression
            self._model = LogisticRegression(C=10.0).fit(self._logit(raw), y)

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def __call__(self, raw):
        p = self._model.predict(raw) if self.kind == "isotonic" else self._model.predict_proba(self._logit(raw))[:, 1]
        return np.clip(p, self.low, self.high)


@dataclass
class BreachModel:
    config: BreachConfig = field(default_factory=BreachConfig.load)
    features: list[str] | None = None       # None = every column

    def _classes(self, r):
        if not self.config.multiclass:
            return (r < -self.config.loss).astype(int)
        return np.digitize(-r, BUCKETS)

    def _raw(self, x) -> np.ndarray:
        proba = self.model.predict_proba(x[self.columns])
        if not self.config.multiclass:
            return proba[:, 1]
        over = [i for i, c in enumerate(self.model.classes_) if c > 0 and BUCKETS[int(c) - 1] >= self.config.loss - 1e-12]
        return proba[:, over].sum(axis=1)

    def fit(self, x: pd.DataFrame, next_return: pd.Series) -> "BreachModel":
        """Rows with an unknown next return, or with any missing feature, are dropped."""
        self.columns = self.features or list(x.columns)
        data = x[self.columns].assign(_r=next_return).dropna()
        r = data.pop("_r").to_numpy()
        y = (r < -self.config.loss).astype(int)
        self.positives = int(y.sum())
        logger.info("breach model: %d breaches of %.1f%% in %d days", self.positives, 100 * self.config.loss, len(y))
        if self.positives < self.config.min_positives:
            raise TooFewBreaches(f"only {self.positives} days with a loss over {self.config.loss:.1%} in {len(y)}; "
                                 f"at least {self.config.min_positives} needed to train")
        train, stop, calibrate = time_blocks(len(data), self.config)
        target = self._classes(r)
        if len(np.unique(target[train])) < 2:
            raise TooFewBreaches("no breaches in the training block")
        seen = np.isin(target[stop], np.unique(target[train]))
        self.model = _fit_trees(data.iloc[train], target[train], data.iloc[stop][seen], target[stop][seen],
                                self.config.seed, n_classes=len(np.unique(target[train])))
        raw = self._raw(data.iloc[calibrate])
        self.calibrator = _Calibrator(self.config.calibration, raw, y[calibrate])
        self.base_rate = float(y.mean())
        self.blocks = {k: [str(data.index[b][0])[:10], str(data.index[b][-1])[:10], int(y[b].sum())]
                       for k, b in (("train", train), ("early_stopping", stop), ("calibration", calibrate))}
        self.last_rows = data.iloc[train].tail(500)
        return self

    def predict_raw(self, x: pd.DataFrame) -> np.ndarray:
        return self._raw(x)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Calibrated breach probability for each row."""
        return self.calibrator(self._raw(x))

    def drivers(self, row: pd.DataFrame, top: int = 6) -> dict:
        """What pushed the latest prediction up or down, and what matters overall. SHAP if installed."""
        method, local, overall = "shap", None, None
        try:
            import shap
            explainer = shap.TreeExplainer(self.model)

            def pick(v):  # older shap returns a list per class, newer a 3-D array
                return v[1] if isinstance(v, list) else v[..., -1] if np.ndim(v) == 3 else v

            overall = np.abs(pick(explainer.shap_values(self.last_rows[self.columns]))).mean(axis=0)
            local = pick(explainer.shap_values(row[self.columns]))[0]
        except Exception as exc:  # noqa: BLE001 - explanations are optional
            logger.info("SHAP not used: %s", exc)
            # How far predictions move, on average, when one feature's values are shuffled between days.
            method, rng, base = "shuffled-feature importance", np.random.default_rng(self.config.seed), self._raw(self.last_rows)
            overall = np.array([np.abs(self._raw(self.last_rows.assign(**{c: rng.permutation(self.last_rows[c].to_numpy())})) - base).mean()
                                for c in self.columns])

        def ranked(values):
            if values is None:
                return []
            order = np.argsort(-np.abs(values))[:top]
            return [{"feature": self.columns[i], "value": float(values[i])} for i in order]
        latest = [{**d, "feature_value": float(row[d["feature"]].iloc[0])} for d in ranked(local)]
        return {"method": method, "overall": ranked(overall), "latest": latest}


def cross_validate(x: pd.DataFrame, next_return: pd.Series, config: BreachConfig, features=None, n_splits: int = 5) -> list[dict]:
    """Expanding-window scores on pre-test data (sklearn TimeSeriesSplit with a gap). Folds that can't train are reported."""
    from sklearn.model_selection import TimeSeriesSplit

    from risk.var_backtest import classifier_report
    data = x[features or list(x.columns)].assign(_r=next_return).dropna()
    r = data.pop("_r")
    out = []
    for k, (train, test) in enumerate(TimeSeriesSplit(n_splits=n_splits, gap=config.gap).split(data)):
        try:
            model = BreachModel(config, features).fit(data.iloc[train], r.iloc[train])
            scores = classifier_report(r.iloc[test] < -config.loss, model.predict(data.iloc[test]), 0.10)
            out.append({"fold": k, "test_start": str(data.index[test[0]])[:10],
                        **{m: scores[m] for m in ("days", "breaches", "roc_auc", "pr_auc", "brier")}})
        except TooFewBreaches as exc:
            out.append({"fold": k, "test_start": str(data.index[test[0]])[:10], "skipped": str(exc)})
    return out


def walk_forward(x: pd.DataFrame, next_return: pd.Series, test_start, config: BreachConfig, features=None,
                 refit_every: int = 63) -> pd.DataFrame:
    """Out-of-sample probabilities from test_start on, skipping blocks with too few breaches before them. Each refit trains on rows whose outcome was known `gap` days before."""
    columns = features or list(x.columns)
    complete = x[columns].dropna()
    test = complete.index[complete.index >= pd.Timestamp(test_start)]
    parts = []
    for start in range(0, len(test), refit_every):
        block = test[start:start + refit_every]
        position = complete.index.get_loc(block[0])
        past = complete.iloc[:position - config.gap]
        try:
            model = BreachModel(config, features).fit(past, next_return.reindex(past.index))
        except TooFewBreaches as exc:
            logger.warning("no breach model for the block starting %s: %s", block[0], exc)
            continue
        rows = complete.loc[block]
        parts.append(pd.DataFrame({"p": model.predict(rows), "raw": model.predict_raw(rows), "base_rate": model.base_rate}, index=block))
    if not parts:
        raise TooFewBreaches(f"never reached {config.min_positives} breaches to train on")
    out = pd.concat(parts)
    out["next_return"] = next_return.reindex(out.index)
    return out.dropna(subset=["next_return"])


def threshold_var(x: pd.DataFrame, next_return: pd.Series, rows: pd.DataFrame, alpha: float, config: BreachConfig,
                  grid=LOSS_GRID) -> tuple[np.ndarray, list[float]]:
    """For each row, the loss L* with calibrated P(loss > L*) = alpha, from one classifier per threshold in `grid`.

    NaN where alpha falls outside the probabilities the grid reaches. Also returns the thresholds that had
    enough breaches to train on.
    """
    used, probabilities = [], []
    for loss in grid:
        try:
            model = BreachModel(BreachConfig(**{**config.__dict__, "loss": loss, "multiclass": False})).fit(x, next_return)
        except TooFewBreaches:
            continue
        used.append(loss)
        probabilities.append(model.predict(rows))
    if len(used) < 2:
        return np.full(len(rows), np.nan), used
    p = np.minimum.accumulate(np.array(probabilities), axis=0)  # a bigger loss can't be more likely than a smaller one
    out = np.full(len(rows), np.nan)
    for j in range(len(rows)):
        column = np.log(p[:, j])
        if column[-1] <= np.log(alpha) <= column[0]:
            # np.interp needs increasing x; break ties from the isotonic steps in favour of the larger loss.
            out[j] = np.interp(-np.log(alpha), -column + 1e-9 * np.arange(len(used)), used)
    return out, used


def quantile_var(x: pd.DataFrame, next_return: pd.Series, rows: pd.DataFrame, alpha: float, config: BreachConfig) -> np.ndarray:
    """VaR from a gradient-boosted alpha-quantile of tomorrow's return in units of EWMA volatility, scaled back."""
    data = x.assign(_r=next_return).dropna()
    z = (data.pop("_r") / data["ewma_vol"]).to_numpy()
    cut = int(len(data) * (1 - config.early_stopping_fraction))
    model = _fit_trees(data.iloc[:cut - config.gap], z[:cut - config.gap], data.iloc[cut:], z[cut:], config.seed,
                       objective="quantile", alpha=alpha)
    return -model.predict(rows[data.columns]) * rows["ewma_vol"].to_numpy()
