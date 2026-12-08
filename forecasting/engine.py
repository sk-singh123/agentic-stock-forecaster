"""
ForecastingEngine: backtests the enabled models (config/models.toml) against held-out history,
then generates and stores future forecasts.

Model groups are handled separately:
  return and price_paths   backtested on price, stored in price_forecasts / forecast_backtest_results
  volatility               backtested on QLIKE, returned to the caller only. Stored volatility lives in
                           risk_metrics (risk/engine.py), so variance and price errors never mix.
best_models() picks one model per group; a group where nothing fits falls back to naive (returns)
or None, and the caller reports it as a skipped step.

Model fitting runs in a thread pool. SQLAlchemy sessions are NOT thread-safe, so every database
read and write happens on the calling thread, before or after the pool. Never use self.db inside
a function submitted to the pool.
"""

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from database.models.backtest_result import ForecastBacktestResult
from database.models.forecast import PriceForecast
from database.queries import get_price_series
from forecasting import backtesting, registry
from forecasting.models.base import BaseForecaster, ModelUnavailable

logger = logging.getLogger(__name__)

ModelFactory = Callable[[int], BaseForecaster]


def _factory(name: str) -> ModelFactory:
    return lambda horizon: registry.create(name)


#: Every enabled model. The argument is the horizon, for callers that swap in their own factories.
DEFAULT_MODELS: dict[str, ModelFactory] = {
    name: _factory(name) for target in registry.TARGET_GROUPS for name in registry.enabled(target)
}
GROUP_METRIC = {"return": "mae", "price_paths": "mae", "volatility": "qlike"}


def best_models(suite: dict[str, dict]) -> dict[str, str | None]:
    """The model with the lowest held-out error in each target group of a run_default_suite() result."""
    best: dict[str, str | None] = {}
    for target, metric in GROUP_METRIC.items():
        scores = {name: r["backtest"][metric] for name, r in suite.items()
                  if name in registry.all_models() and registry.target_of(name) == target
                  and metric in (r.get("backtest") or {})}
        best[target] = min(scores, key=scores.get) if scores else None
    return best


class ForecastingEngine:
    def __init__(self, db: Session, test_size: int = 30, max_workers: int | None = None):
        from config.settings import settings
        self.db = db
        self.test_size = test_size
        self.max_workers = max_workers or settings.forecasting_max_workers
        self._panel: dict[str, pd.DataFrame] = {}

    def load_panel(self, symbols: list[str]) -> None:
        """Give the neural models every stock in the run, not just the one being forecast. Call once per run."""
        if any(registry.unavailable_reason(n) is None for n in DEFAULT_MODELS if registry.is_heavy(n)):
            series = {s: get_price_series(self.db, s) for s in symbols}
            self._panel = {s: p.to_frame("adj_close") for s, p in series.items() if len(p) >= 400}

    def _fit(self, model_factory: ModelFactory, horizon: int, train: pd.Series, symbol: str | None):
        model = model_factory(horizon)
        # Panel rows after the end of `train` are dropped inside the model.
        kwargs = {"panel": self._panel, "symbol": symbol} if registry.is_heavy(getattr(model, "name", "")) else {}
        return model.fit(train, **kwargs)

    # ---- pure compute: NO db access, safe to call from worker threads ----

    def _compute_backtest(self, model_factory: ModelFactory, horizon: int, train: pd.Series, test: pd.Series,
                          symbol: str | None = None) -> dict:
        n_predict = min(horizon, len(test))
        result = self._fit(model_factory, horizon, train, symbol).predict(n_predict)
        actual = test.iloc[:n_predict].to_numpy()
        if result.target == "volatility":
            log_price = np.log(np.r_[train.iloc[-1], actual])
            realized = float(np.sum(np.diff(log_price) ** 2))
            return {"qlike": float(backtesting.qlike(realized, result.cumulative_variance()[-1])),
                    "forecast_volatility": result.annualized_volatility(), "n_test_points": n_predict,
                    "realized_volatility": float(np.sqrt(realized / n_predict * 252))}
        predicted = result.prices()
        return {
            "mae": backtesting.mae(actual, predicted),
            "rmse": backtesting.rmse(actual, predicted),
            "mape": backtesting.mape(actual, predicted),
            "n_test_points": n_predict,
        }

    def _compute_forecast(self, model_factory: ModelFactory, horizon: int, series: pd.Series, symbol: str | None = None):
        """(prices, lower 95%, upper 95%) for return and price_paths models; the ForecastResult for volatility."""
        result = self._fit(model_factory, horizon, series, symbol).predict(horizon)
        if result.target == "volatility":
            return result
        mean = result.prices()
        lower, upper = result.price_interval(95) if 95 in result.lower else ([None] * horizon, [None] * horizon)
        return mean, lower, upper

    # ---- single-model public API ----

    def backtest(self, symbol: str, model_factory: ModelFactory, model_name: str, horizon: int) -> dict | None:
        series = get_price_series(self.db, symbol)
        min_required = self.test_size + 10
        if len(series) < min_required:
            logger.warning("%s: only %d price points, need >= %d for backtesting", symbol, len(series), min_required)
            return None

        train, test = backtesting.time_series_split(series, self.test_size)
        result = self._compute_backtest(model_factory, horizon, train, test, symbol)
        if "mae" not in result:
            raise ValueError(f"'{model_name}' forecasts volatility; its backtest isn't stored with price errors")
        as_of_date = train.index[-1]
        cache = self._load_backtest_cache(symbol, as_of_date, horizon)
        self._upsert_backtest(symbol, model_name, as_of_date, horizon, result, cache)
        self.db.commit()
        return result

    def forecast(self, symbol: str, model_factory: ModelFactory, model_name: str, horizon: int) -> int:
        series = get_price_series(self.db, symbol)
        if series.empty:
            return 0

        forecast = self._compute_forecast(model_factory, horizon, series, symbol)
        if not isinstance(forecast, tuple):
            raise ValueError(f"'{model_name}' forecasts volatility; it has no price forecast to store")
        mean, lower, upper = forecast
        as_of_date = series.index[-1]
        target_dates = pd.bdate_range(start=as_of_date, periods=horizon + 1)[1:]
        cache = self._load_forecast_cache(symbol, as_of_date)

        count = 0
        for i, target_ts in enumerate(target_dates):
            self._upsert_forecast(
                symbol=symbol, model_name=model_name, as_of_date=as_of_date,
                target_date=target_ts.date(), horizon_days=i + 1,
                predicted_value=float(mean[i]),
                lower_bound=float(lower[i]) if lower[i] is not None else None,
                upper_bound=float(upper[i]) if upper[i] is not None else None,
                cache=cache,
            )
            count += 1
        self.db.commit()
        return count

    def _compute_model_suite(self, model_factory: ModelFactory, horizon: int, train: pd.Series, test: pd.Series,
                             series: pd.Series, symbol: str | None = None):
        """One model's backtest and forecast, in one thread. Each half's exception is caught on its own,
        so one failing doesn't hide whether the other would have worked."""
        try:
            backtest_result = self._compute_backtest(model_factory, horizon, train, test, symbol)
        except Exception as e:  # noqa: BLE001
            backtest_result = e
        try:
            forecast_result = self._compute_forecast(model_factory, horizon, series, symbol)
        except Exception as e:  # noqa: BLE001
            forecast_result = e
        return backtest_result, forecast_result

    # ---- batch API: parallel compute phase, then sequential store phase ----

    def run_default_suite(self, symbol: str, horizon: int) -> dict[str, dict]:
        series = get_price_series(self.db, symbol)
        min_required = self.test_size + 10
        if len(series) < min_required:
            logger.warning("%s: only %d price points, need >= %d for backtesting", symbol, len(series), min_required)
            return {name: {"backtest": None, "n_forecasted": 0} for name in DEFAULT_MODELS}

        train, test = backtesting.time_series_split(series, self.test_size)
        backtest_as_of = train.index[-1]
        forecast_as_of = series.index[-1]

        # --- parallel compute phase: one task per model, no self.db access anywhere in here ---
        computed: dict[str, tuple] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            future_to_name = {
                pool.submit(self._compute_model_suite, model_factory, horizon, train, test, series, symbol): model_name
                for model_name, model_factory in DEFAULT_MODELS.items()
            }
            for future in as_completed(future_to_name):
                computed[future_to_name[future]] = future.result()

        # --- sequential store phase: every db write happens here, one model at a time ---
        # Existing rows for every model in the suite are loaded in two queries total
        # (one for backtests, one for forecasts) up front, rather than one SELECT per
        # (model, horizon_day) upsert.
        backtest_cache = self._load_backtest_cache(symbol, backtest_as_of, horizon)
        forecast_cache = self._load_forecast_cache(symbol, forecast_as_of)

        results: dict[str, dict] = {}
        for model_name in DEFAULT_MODELS:
            backtest_outcome, forecast_outcome = computed[model_name]

            failure = backtest_outcome if isinstance(backtest_outcome, Exception) else (
                forecast_outcome if isinstance(forecast_outcome, Exception) else None
            )
            if isinstance(failure, ModelUnavailable):
                results[model_name] = {"skipped": str(failure)}
                continue
            if failure is not None:
                logger.warning("%s: model '%s' failed: %s", symbol, model_name, failure)
                results[model_name] = {"error": str(failure)}
                continue

            if not isinstance(forecast_outcome, tuple):  # a volatility model
                results[model_name] = {"target": "volatility", "backtest": backtest_outcome, "n_forecasted": horizon,
                                       "annualized_volatility": forecast_outcome.annualized_volatility()}
                continue

            self._upsert_backtest(symbol, model_name, backtest_as_of, horizon, backtest_outcome, backtest_cache)

            mean, lower, upper = forecast_outcome
            target_dates = pd.bdate_range(start=forecast_as_of, periods=horizon + 1)[1:]
            n_forecasted = 0
            for i, target_ts in enumerate(target_dates):
                self._upsert_forecast(
                    symbol=symbol, model_name=model_name, as_of_date=forecast_as_of,
                    target_date=target_ts.date(), horizon_days=i + 1,
                    predicted_value=float(mean[i]),
                    lower_bound=float(lower[i]) if lower[i] is not None else None,
                    upper_bound=float(upper[i]) if upper[i] is not None else None,
                    cache=forecast_cache,
                )
                n_forecasted += 1

            results[model_name] = {"backtest": backtest_outcome, "n_forecasted": n_forecasted}

        self.db.commit()
        return results

    def best_model(self, symbol: str, horizon: int) -> str | None:
        """Runs the full suite and returns the return model with the lowest backtest MAE. None if nothing succeeded."""
        return best_models(self.run_default_suite(symbol, horizon))["return"]

    # ---- rolling backtest: multiple historical windows, not just the most recent one ----

    def _compute_rolling_backtest(
        self, model_factory: ModelFactory, horizon: int, series: pd.Series, n_windows: int, symbol: str | None = None
    ) -> dict | None:
        """
        Pure compute, no db access — safe to run in a worker thread.

        A single 30-day holdout window can flatter or unfairly penalize a
        model just by chance (did the market happen to trend steadily
        during that exact window, or whipsaw?). Testing across several independent windows and averaging
        gives a materially more reliable signal for comparing models than
        any one window alone.
        """
        window_maes: list[float] = []
        window_rmses: list[float] = []
        window_mapes: list[float] = []

        for i in range(n_windows):
            # window i=0 is the most recent test_size-sized holdout; i=1 is
            # one full test_size further back in history; etc. Each window
            # uses only data up to its own cutoff — no window ever sees
            # data from a "more recent" window, preserving the same
            # no-lookahead discipline as the single-window backtest.
            cutoff = len(series) - self.test_size * i
            window_series = series.iloc[:cutoff]
            if len(window_series) < self.test_size + 10:
                break  # ran out of history for another window — use what we have

            train, test = backtesting.time_series_split(window_series, self.test_size)
            try:
                result = self._compute_backtest(model_factory, horizon, train, test, symbol)
            except Exception:
                continue  # this window failed for this model — skip it, don't abort the others
            window_maes.append(result["mae"])
            window_rmses.append(result["rmse"])
            if result["mape"] is not None:
                window_mapes.append(result["mape"])

        if not window_maes:
            return None

        return {
            "mean_mae": float(np.mean(window_maes)),
            "std_mae": float(np.std(window_maes)),
            "mean_rmse": float(np.mean(window_rmses)),
            "mean_mape": float(np.mean(window_mapes)) if window_mapes else None,
            "n_windows": len(window_maes),
        }

    def run_rolling_backtest_suite(self, symbol: str, horizon: int, n_windows: int = 3) -> dict[str, dict | None]:
        """
        Rolling-window backtest for every price-forecasting model in DEFAULT_MODELS
        (volatility models aren't measured in price error), computed concurrently (same parallel-compute pattern as run_default_suite —
        no self.db access happens inside the thread pool). Read-only: does
        NOT write to the database, since this is an analysis/ranking tool,
        not a source of stored forecasts.
        """
        series = get_price_series(self.db, symbol)
        models = {n: f for n, f in DEFAULT_MODELS.items() if registry.target_of(n) != "volatility"}
        min_required = self.test_size + 10
        if len(series) < min_required:
            return {name: None for name in models}

        results: dict[str, dict | None] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            future_to_name = {
                pool.submit(self._compute_rolling_backtest, model_factory, horizon, series, n_windows, symbol): model_name
                for model_name, model_factory in models.items()
            }
            for future in as_completed(future_to_name):
                model_name = future_to_name[future]
                try:
                    results[model_name] = future.result()
                except Exception as e:  # noqa: BLE001
                    logger.warning("%s: rolling backtest for '%s' failed: %s", symbol, model_name, e)
                    results[model_name] = None
        return results

    def best_model_rolling(self, symbol: str, horizon: int, n_windows: int = 3) -> str | None:
        """Same idea as best_model(), but ranked by mean MAE across multiple
        rolling windows instead of a single one — a more robust signal for
        which model is consistently good, not just lucky on the latest window."""
        results = self.run_rolling_backtest_suite(symbol, horizon, n_windows)
        candidates = {name: r["mean_mae"] for name, r in results.items()
                      if r is not None and registry.target_of(name) == "return"}
        if not candidates:
            return None
        return min(candidates, key=candidates.get)

    # ---- upsert caches: one SELECT per (symbol, as_of_date[, horizon]) scope instead
    # of one SELECT per individual row being upserted ----

    def _load_backtest_cache(self, symbol: str, as_of_date, horizon_days: int) -> dict[str, ForecastBacktestResult]:
        rows = (
            self.db.query(ForecastBacktestResult)
            .filter_by(symbol=symbol, as_of_date=as_of_date, horizon_days=horizon_days)
            .all()
        )
        return {row.model_name: row for row in rows}

    def _load_forecast_cache(self, symbol: str, as_of_date) -> dict[tuple[str, object], PriceForecast]:
        rows = self.db.query(PriceForecast).filter_by(symbol=symbol, as_of_date=as_of_date).all()
        return {(row.model_name, row.target_date): row for row in rows}

    def _upsert_backtest(
        self, symbol, model_name, as_of_date, horizon_days, result: dict, cache: dict[str, ForecastBacktestResult]
    ) -> None:
        existing = cache.get(model_name)
        if existing:
            existing.mae = result["mae"]
            existing.rmse = result["rmse"]
            existing.mape = result["mape"]
            existing.n_test_points = result["n_test_points"]
        else:
            new_row = ForecastBacktestResult(
                symbol=symbol, model_name=model_name, as_of_date=as_of_date, horizon_days=horizon_days, **result
            )
            self.db.add(new_row)
            cache[model_name] = new_row

    def _upsert_forecast(
        self, symbol, model_name, as_of_date, target_date, horizon_days, predicted_value, lower_bound, upper_bound,
        cache: dict[tuple[str, object], PriceForecast],
    ) -> None:
        key = (model_name, target_date)
        existing = cache.get(key)
        if existing:
            existing.horizon_days = horizon_days
            existing.predicted_value = predicted_value
            existing.lower_bound = lower_bound
            existing.upper_bound = upper_bound
        else:
            new_row = PriceForecast(
                symbol=symbol,
                model_name=model_name,
                as_of_date=as_of_date,
                target_date=target_date,
                horizon_days=horizon_days,
                predicted_value=predicted_value,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
            )
            self.db.add(new_row)
            cache[key] = new_row