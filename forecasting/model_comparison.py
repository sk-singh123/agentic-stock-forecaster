"""
Diebold-Mariano test + walk-forward forecast validation: is one forecasting
model's accuracy SIGNIFICANTLY better than another's, or is the observed
MAE/RMSE difference plausibly noise? Fixes the same gap tonight's
portfolio significance testing fixed for strategies — "NHITS had lower MAE
than ARIMA" is currently just one observed backtest, not a tested claim.

WHY THIS NEEDS ROLLING-ORIGIN FORECASTS, NOT A SINGLE TRAIN/TEST SPLIT —
a real design correction made while building this, not a footnote: a first
version of this module compared one model fit's sequential 1-step,
2-step, ..., h-step predictions against each other from a SINGLE origin.
That's the wrong setup for Diebold-Mariano's autocorrelation correction,
which assumes many h-step-ahead forecasts from DIFFERENT, rolling origins
(consecutive origins share training data and genuinely correlate up to
h-1 lags — that's the case the correction is built for). With a single
origin, the sample size can never exceed h by construction, so the
correction always consumes nearly the whole sample's worth of lags
regardless of the true accuracy difference — the test was structurally
underpowered no matter how different the models actually were, caught via
a test that should have obviously passed and didn't. Fixed by
`rolling_origin_h_step_errors`: many h-step-ahead forecasts from many
rolling origins, which is simultaneously what a genuine Diebold-Mariano
comparison AND proper walk-forward forecast validation require — the two
are the same underlying computation, not separate features.

This module is deliberately isolated from forecasting/engine.py rather
than extending it — that module's return values feed a DB upsert via
**result unpacking (see _upsert_backtest), so this keeps a clean,
separate surface rather than risking that well-tested existing path.

METHODOLOGY: the classic Diebold & Mariano (1995) test, with the Harvey,
Leybourne & Newbold (1997) small-sample correction — recommended whenever
the number of origins isn't large. The correction adjusts the test
statistic and compares it against a Student's t distribution with n-1
degrees of freedom instead of the standard normal, more conservative for
small samples.
"""

import logging

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)

LOSS_FUNCTIONS = {
    "squared": lambda e: e**2,
    "absolute": lambda e: np.abs(e),
}


def diebold_mariano_test(
    actual: np.ndarray, predicted_a: np.ndarray, predicted_b: np.ndarray, h: int = 1, loss: str = "squared"
) -> dict:
    """
    actual, predicted_a, predicted_b: same-length arrays, same test period,
    same forecast horizon for both models.
    h: the forecast horizon (steps ahead) both models were predicting —
       needed for the serial-correlation correction, not just documentation.
    loss: "squared" (penalizes large errors more) or "absolute".

    Returns dm_statistic, p_value, mean_loss_diff (negative = model A had
    lower average loss = model A more accurate on this data), and
    `significant` (p < 0.05). A `note` field explains any degenerate case
    (e.g. identical predictions) rather than silently returning a
    misleadingly clean-looking result.
    """
    actual = np.asarray(actual, dtype=float)
    pred_a = np.asarray(predicted_a, dtype=float)
    pred_b = np.asarray(predicted_b, dtype=float)
    if not (len(actual) == len(pred_a) == len(pred_b)):
        raise ValueError(
            f"actual ({len(actual)}), predicted_a ({len(pred_a)}), predicted_b ({len(pred_b)}) "
            f"must be the same length — same test period, same horizon, for both models."
        )
    n = len(actual)
    if n < 2:
        raise ValueError(f"Need at least 2 test points, got {n}")
    if h < 1:
        raise ValueError(f"h (forecast horizon) must be >= 1, got {h}")
    if loss not in LOSS_FUNCTIONS:
        raise ValueError(f"loss must be one of {list(LOSS_FUNCTIONS)}, got '{loss}'")

    loss_fn = LOSS_FUNCTIONS[loss]
    loss_a = loss_fn(actual - pred_a)
    loss_b = loss_fn(actual - pred_b)
    d = loss_a - loss_b
    d_bar = float(d.mean())

    if np.allclose(d, 0.0):
        return {
            "dm_statistic": 0.0, "p_value": 1.0, "mean_loss_diff": 0.0, "n": n,
            "significant": False,
            "note": "Both models produced identical (or near-identical) errors on every test point — "
                    "nothing to distinguish, not a case of 'no significant difference despite different errors.'",
        }

    gamma_0 = float(np.var(d, ddof=0))
    long_run_var = gamma_0
    max_lag = min(h - 1, n - 1)
    for k in range(1, max_lag + 1):
        gamma_k = float(np.mean((d[k:] - d_bar) * (d[:-k] - d_bar)))
        long_run_var += 2 * gamma_k
    var_d_bar = long_run_var / n

    if var_d_bar <= 0:
        return {
            "dm_statistic": None, "p_value": None, "mean_loss_diff": d_bar, "n": n,
            "significant": False,
            "note": f"Long-run variance estimate came out non-positive ({var_d_bar:.2e}) — this can happen "
                    f"in small samples with strong negative autocorrelation in the loss differential. "
                    f"The test is not reliable here; don't treat this as 'not significant', treat it as "
                    f"'inconclusive with this sample.'",
        }

    dm_stat = d_bar / np.sqrt(var_d_bar)
    # Harvey-Leybourne-Newbold (1997) small-sample correction
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_stat_corrected = float(dm_stat * correction)
    p_value = float(2 * (1 - stats.t.cdf(abs(dm_stat_corrected), df=n - 1)))

    return {
        "dm_statistic": dm_stat_corrected,
        "p_value": p_value,
        "mean_loss_diff": d_bar,
        "n": n,
        "significant": p_value < 0.05,
        "note": None,
    }


def rolling_origin_h_step_errors(series, model_factory, horizon: int, initial_train_size: int, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    THIS is what a valid Diebold-Mariano comparison actually needs — not a
    single model fit compared across steps 1..h, but many INDEPENDENT h-step-
    ahead forecasts, each made from a different, later training origin.

    Why this distinction is load-bearing, not pedantic: DM's h-1-lag
    autocorrelation correction is specifically justified when you have many
    h-step-ahead forecasts from CONSECUTIVE origins (errors from origin t and
    origin t+1 share most of their training data and genuinely correlate up
    to h-1 lags). Comparing one origin's own sequential 1-step, 2-step, ...,
    h-step predictions against each other is a DIFFERENT thing — every
    "observation" comes from the same single fit, so there's no meaningful
    number of independent origins for the correction to operate on, and
    since horizon-length sequences are capped at length h by construction,
    the sample size can never exceed h, making the correction consume
    nearly the entire sample's worth of lags regardless of the true
    difference in accuracy. That was this module's original bug.

    For each origin i = initial_train_size, initial_train_size+step, ...
    (as long as origin+horizon <= len(series)): fit model_factory on
    series[:origin], predict `horizon` steps ahead, keep only the FINAL
    (h-th) predicted value and compare it to the actual value h steps
    after that origin. Returns (actual_h_step, predicted_h_step) arrays,
    one entry per origin.

    COST WARNING: this refits the model at every origin. For fast
    statistical models (naive, drift, ARIMA, ETS, Theta) this is cheap. For
    NHITS specifically, this means retraining the neural network at every
    single origin — with many origins this can be genuinely slow. Use a
    larger `step` (e.g. 5-10) to reduce the number of origins if comparing
    NHITS this way, or restrict rolling-origin DM comparisons to the
    faster statistical models.
    """
    if initial_train_size + horizon > len(series):
        raise ValueError(
            f"initial_train_size ({initial_train_size}) + horizon ({horizon}) exceeds the series "
            f"length ({len(series)}) — there isn't even one valid origin."
        )

    n_origins_expected = len(range(initial_train_size, len(series) - horizon + 1, step))
    logger.info(
        "rolling_origin_h_step_errors: %d origin(s) to fit (initial_train_size=%d, horizon=%d, step=%d, "
        "series length=%d) — this refits the model at EVERY origin; for a slow model (e.g. NHITS) this "
        "can take a while. Progress logs every 10 origins below.",
        n_origins_expected, initial_train_size, horizon, step, len(series),
    )

    actuals, predictions = [], []
    origin = initial_train_size
    n_done = 0
    while origin + horizon <= len(series):
        train = series.iloc[:origin]
        model = model_factory(horizon).fit(train)
        prediction = model.predict(horizon)
        predicted_h_step = prediction[0][-1] if isinstance(prediction, tuple) else prediction[-1]
        actual_h_step = series.iloc[origin + horizon - 1]
        actuals.append(actual_h_step)
        predictions.append(predicted_h_step)
        n_done += 1
        if n_done % 10 == 0 or n_done == n_origins_expected:
            logger.info("rolling_origin_h_step_errors: fit %d/%d origins", n_done, n_origins_expected)
        origin += step

    if len(actuals) < 2:
        raise ValueError(
            f"Only {len(actuals)} rolling origin(s) fit in this series with initial_train_size="
            f"{initial_train_size}, horizon={horizon}, step={step} — need at least 2 for any "
            f"meaningful comparison. Lower initial_train_size/step, or provide more history."
        )
    return np.array(actuals), np.array(predictions)


def compare_forecast_models(
    series, model_factory_a, model_factory_b, model_name_a: str, model_name_b: str,
    horizon: int, initial_train_size: int, step: int = 1, loss: str = "squared",
) -> dict:
    """Walk-forward comparison: both models are evaluated across the SAME
    sequence of rolling origins (see rolling_origin_h_step_errors — this is
    what makes the Diebold-Mariano test's autocorrelation correction
    actually valid, unlike this function's original single-split design).
    `lower_loss_model` is always reported (purely descriptive);
    `significantly_better_model` is None unless the difference clears the
    significance test."""
    actual_a, pred_a = rolling_origin_h_step_errors(series, model_factory_a, horizon, initial_train_size, step)
    actual_b, pred_b = rolling_origin_h_step_errors(series, model_factory_b, horizon, initial_train_size, step)
    if len(actual_a) != len(actual_b) or not np.allclose(actual_a, actual_b):
        raise ValueError(
            "Both models must be evaluated on the identical rolling-origin schedule (same actual values "
            "at each origin) — got mismatched origins. This shouldn't happen if both calls used the same "
            "series/horizon/initial_train_size/step; check those match exactly."
        )

    dm_result = diebold_mariano_test(actual_a, pred_a, pred_b, h=horizon, loss=loss)
    lower_loss_model = model_name_a if dm_result["mean_loss_diff"] < 0 else model_name_b

    return {
        "model_a": model_name_a,
        "model_b": model_name_b,
        "n_origins": len(actual_a),
        "lower_loss_model": lower_loss_model,
        "significantly_better_model": lower_loss_model if dm_result["significant"] else None,
        **dm_result,
    }