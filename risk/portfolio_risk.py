"""
One risk report for a draft portfolio: Method 2 (EWMA + EVT VaR) always, Method 1 (breach model) when it can run.

Used by the agent's risk node and the dashboard. Anything that can't be computed is marked skipped with a reason.
"""

from __future__ import annotations

import importlib.util

import pandas as pd

from forecasting.models.base import ModelUnavailable
from risk.breach_model import BreachConfig, BreachModel, backend, walk_forward
from risk.ewma_evt_var import MIN_HISTORY, VaRConfig, current_var, exceptions_table, risk_config, rolling_var
from risk.exposure import apply_exposure, recommended_exposure, traffic_light
from risk.features import FeatureSet, build_features
from risk.var_backtest import classifier_report, reliability_table, var_backtest

HEADLINE_METHOD, HEADLINE_ALPHA = "fhs_evt", 0.01
CHART_METHODS = ("ewma_normal", "historical", "fhs_evt")
CHART_DAYS = 500


def breach_model_unavailable() -> str | None:
    """Why Method 1 can't run here, or None."""
    from config.settings import settings
    if settings.heavy_models == "off" or (settings.heavy_models == "auto" and settings.demo_mode):
        return "the breach model is skipped in light mode (set HEAVY_MODELS=on to run it)"
    if importlib.util.find_spec("sklearn") is None:
        return "the breach model needs scikit-learn"
    return None


def _breach_report(features: FeatureSet, config: BreachConfig) -> dict:
    x = features.x.dropna(axis=1, how="all")
    complete = x.dropna()
    if len(complete) < 400:
        raise ModelUnavailable(f"only {len(complete)} days with every feature; the breach model needs 400")
    if complete.index[-1] != x.index[-1]:
        gaps = list(x.columns[x.iloc[-1].isna()])
        raise ModelUnavailable(f"the latest day is missing {', '.join(gaps)}, so there is no current breach probability")
    model = BreachModel(config).fit(complete, features.next_return)
    # Out-of-sample record: the last quarter of the history, refitting as it goes.
    test_start = complete.index[int(len(complete) * 0.75)]
    threshold = risk_config()["exposure"]["probability_threshold"]
    try:
        past = walk_forward(complete, features.next_return, test_start, config)
        breach = past["next_return"] < -config.loss
        backtest = {**classifier_report(breach, past["p"], threshold, past["next_return"]), "from": str(past.index[0])[:10],
                    "reliability": reliability_table(breach, past["p"]).to_dict("records")}
    except ModelUnavailable as exc:
        backtest = {"skipped": str(exc)}
    latest = complete.tail(1)
    return {"status": "ok", "p_breach": float(model.predict(latest)[0]), "loss": config.loss, "as_of": str(latest.index[0])[:10],
            "training_breaches": model.positives, "base_rate": model.base_rate, "engine": backend(),
            "calibration": model.calibrator.kind, "blocks": model.blocks, "drivers": model.drivers(latest),
            "missing_features": features.missing, "backtest": backtest}


def portfolio_risk_report(prices: pd.DataFrame, weights: dict[str, float], volumes: pd.DataFrame | None = None,
                          benchmark: pd.Series | None = None, macro: dict | None = None,
                          run_breach_model: bool | None = None) -> dict:
    """Raises ValueError only if there isn't enough history for Method 2."""
    config = VaRConfig.load()
    prices = prices.copy()
    prices.index = pd.to_datetime(prices.index)
    clean = prices[list(weights)].dropna()
    if len(clean) <= MIN_HISTORY + 1:
        raise ValueError(f"portfolio VaR needs more than {MIN_HISTORY} days on which every stock has a price; "
                         f"there are {len(clean)}")
    features = build_features(clean, weights, volumes, benchmark, macro, config.decay)
    returns = features.returns
    now = current_var(returns, config)
    rolling = rolling_var(returns, CHART_METHODS, config, start=MIN_HISTORY)
    exceptions = exceptions_table(rolling, HEADLINE_METHOD, HEADLINE_ALPHA)
    headline = now["estimates"][HEADLINE_METHOD][f"{HEADLINE_ALPHA:g}"]
    key = f"{HEADLINE_METHOD}_{HEADLINE_ALPHA:g}"
    report = {
        "status": "ok", "as_of": str(returns.index[-1])[:10], "observations": len(returns),
        "sigma_daily": now["sigma_daily"], "sigma_annual": now["sigma_annual"],
        "headline": {"method": HEADLINE_METHOD, "alpha": HEADLINE_ALPHA, **headline},
        "var": now["estimates"], "failed_methods": now["failed"], "evt": now["evt"], "es_99_sample_mean": now["es_99_sample_mean"],
        "traffic_light": traffic_light(exceptions, headline["var"], HEADLINE_ALPHA),
        "var_backtest": var_backtest(rolling["return"], rolling[f"var_{key}"], HEADLINE_ALPHA, rolling[f"es_{key}"]),
        "exceptions": [{"date": str(d)[:10], "return": float(row["return"]), "var": float(row["var"])}
                       for d, row in exceptions[exceptions["breach"]].tail(15).iterrows()]}
    recent = rolling.tail(CHART_DAYS)
    report["chart"] = {"dates": [str(d)[:10] for d in recent.index], "return": recent["return"].tolist(),
                       "sigma": recent["sigma"].tolist(),
                       **{m: recent[f"var_{m}_{HEADLINE_ALPHA:g}"].tolist() for m in CHART_METHODS}}

    reason = breach_model_unavailable() if run_breach_model is None else None if run_breach_model else "not requested"
    if reason is None:
        try:
            report["breach_model"] = _breach_report(features, BreachConfig.load())
        except ModelUnavailable as exc:
            reason = str(exc)
        except Exception as exc:  # noqa: BLE001 - Method 2 still stands
            reason = f"breach model failed ({type(exc).__name__}: {exc})"[:200]
    if reason is not None:
        report["breach_model"] = {"status": "skipped", "reason": reason}
        report["exposure"] = {"status": "skipped", "reason": f"no breach probability: {reason}"}
        return report
    suggestion = recommended_exposure(report["breach_model"]["p_breach"])
    if suggestion["reduce"]:
        suggestion["weights_with_cash"] = apply_exposure(dict(weights), suggestion["exposure"])
    report["exposure"] = {"status": "ok", **suggestion}
    return report


def portfolio_objections(report: dict) -> list[dict]:
    """The critic's rules for a portfolio risk report. Same shape as CriticEngine's objections."""
    if report.get("status") != "ok":
        return []
    limits = risk_config()
    out = []

    def add(criterion, severity, evidence, explanation):
        out.append({"criterion": criterion, "severity": severity, "evidence": evidence, "explanation": explanation})

    light = report["traffic_light"]
    if light["colour"] == "red":
        add("red_traffic_light", "high",
            f"{light['exceptions']} VaR exceptions in {light['days']} days (expected {light['expected_exceptions']:.1f}); "
            f"today's VaR is above {light['var_percentile']:.0%} of its history",
            "Either the VaR model is failing or risk is extreme for this portfolio. Don't size positions on it unexamined.")
    if light["var_percentile"] > limits["critic"]["var_percentile"]:
        add("high_var", "medium",
            f"1-day 99% VaR of {report['headline']['var']:.1%} is above {light['var_percentile']:.0%} of its own history",
            "The portfolio's risk is unusually high right now, whatever its long-run average.")
    if report["evt"]["fallback"]:
        add("evt_fallback", "low", f"tail model not used: {report['evt']['reason']}",
            "The 0.1% VaR comes from a handful of past days, so treat it as a rough figure.")
    breach = report["breach_model"]
    if breach["status"] == "ok":
        threshold = limits["exposure"]["probability_threshold"]
        if breach["p_breach"] > threshold:
            add("breach_probability", "medium",
                f"model probability of a one-day loss over {breach['loss']:.0%} is {breach['p_breach']:.1%} (threshold {threshold:.0%})",
                f"Suggested exposure {report['exposure']['exposure']:.0%}, with the rest in cash. A suggestion: the weights are unchanged.")
        error, tolerance = breach["backtest"].get("calibration_error"), limits["breach"]["max_calibration_error"]
        if error is not None and error > tolerance:
            add("poor_calibration", "medium", f"breach probabilities were off by {error:.1%} on average (tolerance {tolerance:.0%})",
                "The breach probability doesn't mean what it says, so don't act on its exact value.")
    elif "at least" in breach["reason"] and "needed to train" in breach["reason"]:
        add("too_few_breaches", "low", breach["reason"], "Losses that big are too rare in this history for a model to learn from.")
    return out
