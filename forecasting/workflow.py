"""
Per-stock evaluation for the dashboard and chat: fit every requested model at several past dates,
pick one per target group on those dates, then score the picks on a final block they never saw.

Groups are never ranked against each other. Return models compete on price error, volatility
models on QLIKE, Monte Carlo models on CRPS.
"""
import hashlib

import numpy as np
import pandas as pd

from forecasting import backtesting, registry
from forecasting.models.base import ForecastResult, ModelUnavailable, as_history

DEFAULT_MODELS = ("naive", "arima", "rolling_std", "ewma", "garch", "egarch", "mc_gbm", "mc_bootstrap")


def run_model(name: str, history: pd.DataFrame, horizon: int, panel=None, symbol=None) -> ForecastResult:
    """Fit one registered model on `history` and forecast. `panel` (symbol -> frame) is used by the neural models only."""
    model = registry.create(name)
    if registry.is_heavy(name):
        return model.fit(history, panel=panel, symbol=symbol).predict(horizon)
    return model.fit(history).predict(horizon)


def _weekdays_after(last, horizon):
    return pd.bdate_range(pd.Timestamp(last).normalize() + pd.Timedelta(days=1), periods=horizon)


def _weekday_warning(exchange, verified_through):
    return (f"{exchange} holidays are only verified through {verified_through}. Forecast dates after "
            f"31 Dec {verified_through} assume every weekday trades, so a few may fall on exchange holidays. "
            "Upgrade pandas-market-calendars once the exchange publishes its holiday list.")


def future_trading_days(country, last, horizon):
    """Next `horizon` trading dates after `last`, plus a warning when any date is a weekday guess.

    Verified sessions come from pandas-market-calendars, or from the bundled 2026 file when
    that package is missing. Past verified coverage the dates fall back to Mon-Fri instead
    of refusing to forecast, and the warning says so.
    """
    last = pd.Timestamp(last).normalize()
    try:
        import pandas_market_calendars as mcal
    except ModuleNotFoundError:
        import json
        from pathlib import Path
        data = json.loads((Path(__file__).resolve().parents[1]/"config/trading_sessions_2026.json").read_text())
        sessions = pd.to_datetime(data["sessions"].get(country, []))
        if last < pd.Timestamp(data["start"]) - pd.Timedelta(days=1):
            raise ValueError("pandas-market-calendars is not installed and the bundled sessions start in 2026. "
                             "Run: python -m pip install -r requirements-core.txt")
        dates = sessions[sessions > last][:horizon]
        if len(dates) == horizon:
            return dates, None
        extra = _weekdays_after(dates[-1] if len(dates) else last, horizon - len(dates))
        exchange = "NSE" if country == "India" else "NYSE"
        return dates.append(extra), _weekday_warning(exchange, sessions.max().year)

    from config.market_universe import MARKET_METADATA
    calendar = mcal.get_calendar(MARKET_METADATA[country]["calendar"])
    first = last + pd.Timedelta(days=1)
    dates = calendar.valid_days(first, first + pd.Timedelta(days=horizon*3+30)).tz_localize(None)
    warning = None
    if country == "India":
        # NSE circular CMTR71775 schedules this special Sunday session.
        special = pd.Timestamp("2026-11-08")
        if first <= special <= first + pd.Timedelta(days=horizon*3+30):
            dates = dates.union(pd.DatetimeIndex([special])).sort_values()
        # NSE holidays are ad hoc (published each December), so a year with no entries is
        # not "no holidays", it's "not published yet". Those dates are plain weekdays here.
        verified_through = max(pd.Timestamp(d).year for d in calendar.adhoc_holidays)
        if len(dates) and dates[min(horizon, len(dates))-1].year > verified_through:
            warning = _weekday_warning("NSE", verified_through)
    if len(dates) < horizon:
        raise ValueError("Exchange calendar cannot cover the forecast horizon")
    return dates[:horizon], warning


def future_dates(country, last, horizon):
    return future_trading_days(country, last, horizon)[0]


def _requested(names) -> list[str]:
    """Registered names, with each group's baseline added when the group is used at all."""
    names = list(dict.fromkeys(["naive", *names]))
    if any(registry.target_of(n) == "volatility" for n in names) and "rolling_std" not in names:
        names.append("rolling_std")
    return names


def _return_entry(fold_results, hold, future, truth, hold_actual, origin_price, scale):
    predicted = hold.prices()
    error = predicted - hold_actual
    low, high = hold.price_interval(95)
    future_bands = {k: future.price_interval(k) for k in (80, 95)}
    return {
        "target": "return", "future": future.prices().tolist(),
        "lower": future_bands[95][0].tolist(), "upper": future_bands[95][1].tolist(),
        **{f"{side}_{k}": future_bands[k][i].tolist() for k in (80, 95) for i, side in enumerate(("lower", "upper"))},
        "interval_method": "The model's own 80% and 95% prediction intervals",
        "selection_mae": float(np.abs(np.array([r.prices() for r in fold_results]) - truth).mean()),
        "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mase": float(np.abs(error).mean() / scale) if scale > 0 else None,
        # A model that forecasts no change makes no directional call, right or wrong.
        "directional_accuracy": None if np.allclose(hold.point, 0) else
            float(np.mean(np.sign(predicted - origin_price) == np.sign(hold_actual - origin_price))),
        "coverage": float(np.mean((hold_actual >= low) & (hold_actual <= high))),
        "actual": hold_actual.tolist(), "predicted": predicted.tolist(), "errors": error.tolist(),
        "hold_lower": low.tolist(), "hold_upper": high.tolist(), "params": future.params}


def _volatility_entry(fold_results, hold, future, fold_rv, hold_rv, horizon):
    annual = np.sqrt(252)
    entry = {
        "target": "volatility",
        "selection_qlike": float(np.mean([backtesting.qlike(rv, r.cumulative_variance()[-1])
                                          for rv, r in zip(fold_rv, fold_results)])),
        "qlike": float(backtesting.qlike(hold_rv, hold.cumulative_variance()[-1])),
        "holdout_forecast_volatility": hold.annualized_volatility(),
        "holdout_realized_volatility": float(np.sqrt(hold_rv / horizon) * annual),
        "annualized_volatility": future.annualized_volatility(),
        "path": (np.sqrt(future.point) * annual).tolist(), "params": future.params}
    for level in future.lower:
        entry[f"lower_{level}"] = (np.sqrt(future.lower[level]) * annual).tolist()
        entry[f"upper_{level}"] = (np.sqrt(future.upper[level]) * annual).tolist()
    return entry


def _distribution_entry(fold_results, hold, future, fold_returns, hold_return, horizon):
    risk = future.params["risk"]
    return {
        "target": "price_paths",
        "selection_crps": float(np.mean([backtesting.crps(r, horizon, a) for r, a in zip(fold_results, fold_returns)])),
        "crps": backtesting.crps(hold, horizon, hold_return),
        "holdout_inside_95": bool(hold.lower[95][-1] <= hold_return <= hold.upper[95][-1]),
        "median": future.prices().tolist(),
        **{f"{side}_{k}": future.price_interval(k)[i].tolist() for k in (80, 95) for i, side in enumerate(("lower", "upper"))},
        "risk": risk, "paths": future.params["paths"]}


def evaluate(series, horizon=20, names=DEFAULT_MODELS, folds=8, country="US", panel=None, symbol=None):
    """`series`: adjusted closes, or a frame with adj_close (and volume, which the neural models use)."""
    frame = as_history(series.dropna() if isinstance(series, pd.Series) else series)
    if frame.index.has_duplicates:
        raise ValueError("Forecasts require unique dates and positive finite prices")
    s = frame["adj_close"]
    if not 1 <= horizon <= 63 or folds < 4 or len(s) < 100 + (folds + 1) * horizon:
        raise ValueError("Insufficient history: need 100 training observations plus (folds + 1) × horizon")
    dates, calendar_warning = future_trading_days(country, s.index[-1], horizon)
    cuts = [len(s) - (folds + 1 - i) * horizon for i in range(folds)]
    hold_cut = len(s) - horizon
    logp = np.log(s.to_numpy())
    names = _requested(names)

    fitted, failures, skipped = {}, {}, {}
    for name in names:
        try:
            fitted[name] = [run_model(name, frame.iloc[:cut], horizon, panel, symbol) for cut in (*cuts, hold_cut, len(s))]
        except ModelUnavailable as exc:
            skipped[name] = str(exc)
        except Exception as exc:  # noqa: BLE001 - one model failing must not take the others down
            failures[name] = f"Unavailable or failed: {type(exc).__name__}"
    if "naive" not in fitted:
        raise ValueError("Naive baseline failed")

    truth = np.array([s.iloc[cut:cut + horizon].to_numpy() for cut in cuts])
    hold_actual = s.iloc[hold_cut:].to_numpy()
    moves = [logp[cut + horizon - 1] - logp[cut - 1] for cut in (*cuts, hold_cut)]
    realized = [float(np.sum(np.diff(logp[cut - 1:cut + horizon]) ** 2)) for cut in (*cuts, hold_cut)]
    scale = float(np.abs(np.diff(s.iloc[:hold_cut])).mean())

    groups = {"return": {}, "volatility": {}, "price_paths": {}}
    for name, results in fitted.items():
        past, hold, future = results[:folds], results[folds], results[folds + 1]
        target = registry.target_of(name)
        if target == "return":
            entry = _return_entry(past, hold, future, truth, hold_actual, s.iloc[hold_cut - 1], scale)
        elif target == "volatility":
            entry = _volatility_entry(past, hold, future, realized[:folds], realized[folds], horizon)
        else:
            entry = _distribution_entry(past, hold, future, moves[:folds], moves[folds], horizon)
        groups[target][name] = entry

    def pick(group, key):
        return min(groups[group], key=lambda m: groups[group][m][key]) if groups[group] else None

    return {"models": groups["return"], "selected_model": pick("return", "selection_mae"),
            "volatility": {"models": groups["volatility"], "selected_model": pick("volatility", "selection_qlike")},
            "distribution": {"models": groups["price_paths"], "selected_model": pick("price_paths", "selection_crps")},
            "failures": failures, "skipped": skipped,
            "input_sha256": hashlib.sha256(pd.util.hash_pandas_object(s, index=True).values.tobytes()).hexdigest(),
            "dates": [str(d.date()) for d in dates], "calendar_warning": calendar_warning,
            "holdout_dates": [str(d.date()) for d in s.index[hold_cut:]],
            "cutoffs": [str(s.index[c - 1].date()) for c in cuts],
            "settings": {"horizon": horizon, "folds": folds, "names": names, "country": country, "seed": 7},
            "note": "Accuracy of adjusted-price forecasts, not strategy returns. Today's curated selection has survivorship and selection bias."}
