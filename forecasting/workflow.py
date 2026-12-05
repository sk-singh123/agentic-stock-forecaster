"""Chronological model selection, separate holdout, horizon-specific calibration."""
import numpy as np
import pandas as pd
import hashlib
from forecasting.models.naive import NaiveForecaster, DriftForecaster
from forecasting.models.arima_model import ARIMAForecaster
from forecasting.models.ets_model import ExponentialSmoothingForecaster
from forecasting.models.theta_model import ThetaForecaster


class LagRidge:
    """Recursive ridge regression on 10 lagged log returns; fit-only standardization."""
    def fit(self, train):
        r = np.diff(np.log(train.to_numpy()))
        x = np.array([r[i-10:i] for i in range(10, len(r))])
        y = r[10:]
        self.mean, self.std = x.mean(0), np.maximum(x.std(0), 1e-8)
        z = np.column_stack([np.ones(len(x)), (x-self.mean)/self.std])
        penalty = np.eye(11) * 10
        penalty[0, 0] = 0
        self.coef = np.linalg.solve(z.T @ z + penalty, z.T @ y)
        self.last, self.lags = float(train.iloc[-1]), list(r[-10:])
        return self

    def predict(self, horizon):
        lags, value, result = self.lags.copy(), self.last, []
        for _ in range(horizon):
            r = float(np.r_[1, (np.array(lags[-10:])-self.mean)/self.std] @ self.coef)
            value *= np.exp(np.clip(r, -.3, .3))
            result.append(value)
            lags.append(r)
        return np.array(result)


def factories(names, horizon):
    choices = {"naive": NaiveForecaster, "drift": DriftForecaster, "arima": ARIMAForecaster,
               "ets": ExponentialSmoothingForecaster, "theta": ThetaForecaster, "lag_ridge": LagRidge}
    if "nhits" in names:
        from forecasting.models.neural_model import NHITSForecaster
        choices["nhits"] = lambda: NHITSForecaster(horizon=horizon, max_steps=100, accelerator="cpu")
    return {name: choices[name] for name in dict.fromkeys(["naive", *names])}


def point(factory, train, horizon):
    result = factory().fit(train).predict(horizon)
    result = np.asarray(result[0] if isinstance(result, tuple) else result, dtype=float)
    if result.shape != (horizon,) or not np.isfinite(result).all():
        raise ValueError("Model produced invalid forecasts")
    return result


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


def evaluate(series, horizon=20, names=("naive", "drift", "lag_ridge"), folds=8, country="US"):
    s = series.dropna().sort_index()
    if not 1 <= horizon <= 63 or folds < 4 or len(s) < 100 + (folds+1)*horizon:
        raise ValueError("Insufficient history: need 100 training observations plus (folds + 1) × horizon")
    if s.index.has_duplicates or not np.isfinite(s).all() or (s <= 0).any():
        raise ValueError("Forecasts require unique dates and positive finite prices")
    dates, calendar_warning = future_trading_days(country, s.index[-1], horizon)
    cuts = [len(s)-(folds+1-i)*horizon for i in range(folds)]
    registry = factories(names, horizon)
    paths, failures = {}, {}
    for name, factory in registry.items():
        try:
            paths[name] = np.array([point(factory, s.iloc[:cut], horizon) for cut in cuts])
        except Exception as exc:
            failures[name] = f"Unavailable or failed: {type(exc).__name__}"
    if "naive" not in paths:
        raise ValueError("Naive baseline failed")
    truth = np.array([s.iloc[cut:cut+horizon].to_numpy() for cut in cuts])
    selection_count = max(2, folds//2)
    selection_mae = {name: float(np.abs(pred[:selection_count]-truth[:selection_count]).mean()) for name, pred in paths.items()}
    top = sorted(selection_mae, key=selection_mae.get)[:2]
    if len(top) == 2:
        ensemble = (paths[top[0]] + paths[top[1]]) / 2
        score = float(np.abs(ensemble[:selection_count]-truth[:selection_count]).mean())
        if score < min(selection_mae.values()):
            paths["ensemble"] = ensemble
            selection_mae["ensemble"] = score
    winner = min(selection_mae, key=selection_mae.get)
    hold_cut = len(s)-horizon
    hold_actual = s.iloc[hold_cut:].to_numpy()
    models = {}
    for name, predictions in paths.items():
        try:
            def predict(train):
                if name == "ensemble":
                    return sum(point(registry[x], train, horizon) for x in top)/2
                return point(registry[name], train, horizon)
            hold = predict(s.iloc[:hold_cut])
            future = predict(s)
            # Later pre-holdout folds calibrate; held-out observations never affect intervals or winner.
            errors = np.abs(predictions[selection_count:]-truth[selection_count:])
            # Small samples: use maximum residual, label exploratory; no promised nominal coverage.
            radius = np.max(errors, axis=0)
            scale = float(np.abs(np.diff(s.iloc[:hold_cut])).mean())
            residual = hold-hold_actual
            models[name] = {"future": future.tolist(), "lower": (future-radius).tolist(), "upper": (future+radius).tolist(),
                "interval_method": f"Horizon-specific maximum absolute error from {len(errors)} calibration origins; exploratory, no nominal coverage guarantee",
                "selection_mae": selection_mae[name], "mae": float(np.abs(residual).mean()),
                "rmse": float(np.sqrt(np.mean(residual**2))), "mase": float(np.abs(residual).mean()/scale) if scale > 0 else None,
                "directional_accuracy": float(np.mean(np.sign(hold-s.iloc[hold_cut-1]) == np.sign(hold_actual-s.iloc[hold_cut-1]))),
                "coverage": float(np.mean(np.abs(residual) <= radius)), "actual": hold_actual.tolist(), "predicted": hold.tolist(),
                "errors": residual.tolist(), "hold_lower": (hold-radius).tolist(), "hold_upper": (hold+radius).tolist()}
        except Exception as exc:
            failures[name] = f"Final fitting failed: {type(exc).__name__}"
    return {"models": models, "failures": failures, "selected_model": winner,
            "input_sha256": hashlib.sha256(pd.util.hash_pandas_object(s,index=True).values.tobytes()).hexdigest(),
            "dates": [str(d.date()) for d in dates], "calendar_warning": calendar_warning, "holdout_dates": [str(d.date()) for d in s.index[hold_cut:]],
            "cutoffs": [str(s.index[c-1].date()) for c in cuts], "settings": {"horizon": horizon, "folds": folds,
            "names": list(registry), "country": country, "selection_origins": selection_count, "seed": 0},
            "note": "Accuracy of adjusted-price forecasts, not strategy returns. Today's curated selection has survivorship and selection bias."}
