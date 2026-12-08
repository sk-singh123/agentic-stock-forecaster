"""
PortfolioEngine: the bridge between "data already in the database" and
"a portfolio allocation." Two inputs the optimizer needs, both derived
from data this project already collects rather than anything new:

  1. Expected returns — from the most recent PriceForecast for each symbol,
     using ONE named return model ("arima", "cnn_lstm" or "gnn_lstm"), or
     "momentum" (the past year's average return, skipping the last month),
     which needs no forecast. A symbol without one is SKIPPED with a warning,
     not silently defaulted to zero: a fabricated "0% expected return" would
     quietly bias the optimizer against that symbol. No return model in this
     project beats naive (see RESULTS.md), so max_sharpe on any of them is a
     comparison, not a recommendation.

  2. Covariance — from realized historical daily returns over a trailing
     window (reusing CorrelationEngine.build_returns_matrix rather than
     re-implementing the same reconciliation/alignment logic), NOT from
     anything forecasted. This is deliberate: covariance is comparatively
     stable and well-estimated from history, while APPLYING a forecast
     model's own uncertainty to build a forecasted covariance would
     compound one model's errors into another. Ledoit-Wolf shrinkage by
     default; covariance="sample" gives the plain estimate.

Both are annualized (252 trading days) before being handed to the
optimizer, matching the convention risk/metrics.py already uses for
volatility (sqrt(252) scaling) — expected returns are compounded from
the forecast's horizon-period return to an annual-equivalent rather than
just linearly scaled, since returns compound and volatility doesn't.

MULTI-CURRENCY (opt-in via `normalize_currency=True`): when combining
symbols from different exchanges (e.g. US tickers with NSE/BSE-listed
Indian tickers), covariance is computed from USD-CONVERTED historical
prices (see portfolio/currency.py for why this matters — mixing raw
local-currency returns silently omits real FX co-movement, it doesn't
error). Expected returns are NOT currency-converted: each symbol's
forecasted return is used as-is in its local currency, which implicitly
assumes FX stays flat over the forecast horizon — an honestly-stated
simplification (this project has no FX forecasting model), not a full
currency-aware return projection. Default is `normalize_currency=False`,
which preserves the exact single-currency behavior this engine had
before multi-currency support existed — nothing changes unless you ask for it.
"""

import logging
from datetime import date as date_type

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from correlation.engine import CorrelationEngine
from correlation.returns import compute_log_returns
from database.models.forecast import PriceForecast
from database.models.portfolio_allocation import PortfolioAllocation
from database.queries import get_price_series
from portfolio.currency import convert_to_usd, infer_currency, usd_fx_ticker
from portfolio.metrics import (
    portfolio_expected_return,
    portfolio_sharpe,
    portfolio_volatility,
    weight_concentration_hhi,
)
from portfolio.optimizer import STRATEGIES, ledoit_wolf_covariance, min_cvar

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252
DEFAULT_FORECAST_MODEL = "arima"
MOMENTUM_WINDOW = (252, 21)  # from a year ago to a month ago


class InsufficientDataError(Exception):
    """Raised when there isn't enough real data to construct a portfolio —
    never silently falls back to fabricated numbers instead."""


class PortfolioEngine:
    def __init__(
        self,
        db: Session,
        risk_free_rate_annual: float = 0.0,
        correlation_window_days: int = 90,
        normalize_currency: bool = False,
        covariance: str = "ledoit_wolf",
    ):
        if covariance not in ("ledoit_wolf", "sample"):
            raise ValueError("covariance must be 'ledoit_wolf' or 'sample'")
        self.covariance = covariance
        self.db = db
        self.risk_free_rate_annual = risk_free_rate_annual
        self.correlation_window_days = correlation_window_days
        self.normalize_currency = normalize_currency

    def _expected_returns(self, symbols: list[str], forecast_model: str) -> pd.Series:
        """Annualized expected return per symbol, derived from each symbol's
        most recent stored forecast under `forecast_model`. Symbols missing
        that forecast (or missing a price to compute a return against) are
        left out of the returned Series entirely — callers decide what to
        do about a partial universe, this method never guesses."""
        if forecast_model == "momentum":
            return self._momentum_returns(symbols)
        values = {}
        for symbol in symbols:
            latest_as_of = (
                self.db.query(PriceForecast.as_of_date)
                .filter_by(symbol=symbol, model_name=forecast_model)
                .order_by(PriceForecast.as_of_date.desc())
                .limit(1)
                .scalar()
            )
            if latest_as_of is None:
                logger.warning(
                    "PortfolioEngine: no '%s' forecast stored for %s — excluded from this allocation "
                    "(run forecasting for this symbol/model first)", forecast_model, symbol,
                )
                continue

            forecast_row = (
                self.db.query(PriceForecast)
                .filter_by(symbol=symbol, model_name=forecast_model, as_of_date=latest_as_of)
                .order_by(PriceForecast.horizon_days.desc())
                .first()
            )
            price_series = get_price_series(self.db, symbol)
            if price_series.empty:
                logger.warning("PortfolioEngine: no price history for %s — excluded", symbol)
                continue
            current_price = price_series.asof(latest_as_of)
            if pd.isna(current_price):
                logger.warning(
                    "PortfolioEngine: no price on or before %s for %s — excluded", latest_as_of, symbol
                )
                continue

            horizon_return = (forecast_row.predicted_value / current_price) - 1.0
            horizon_days = forecast_row.horizon_days
            # Compound the horizon-period return to an annual-equivalent rate,
            # e.g. a +2% return over 14 days compounds to a much larger annual
            # figure than 2% * (252/14) would suggest — same reason
            # CAGR isn't computed by simple multiplication.
            annualized = (1 + horizon_return) ** (TRADING_DAYS_PER_YEAR / horizon_days) - 1
            values[symbol] = annualized

        return pd.Series(values, dtype=float)

    def _momentum_returns(self, symbols: list[str]) -> pd.Series:
        """Annualized average log return from a year ago to a month ago. Symbols with under a year of prices are left out."""
        far, near = MOMENTUM_WINDOW
        values = {}
        for symbol in symbols:
            prices = get_price_series(self.db, symbol)
            if len(prices) <= far:
                logger.warning("PortfolioEngine: under a year of prices for %s — excluded from momentum", symbol)
                continue
            values[symbol] = float(np.log(prices.iloc[-near - 1] / prices.iloc[-far - 1]) / (far - near) * TRADING_DAYS_PER_YEAR)
        return pd.Series(values, dtype=float)

    def _cov(self, returns: pd.DataFrame) -> pd.DataFrame:
        if self.covariance == "ledoit_wolf" and len(returns.dropna()) >= 30:
            return ledoit_wolf_covariance(returns, TRADING_DAYS_PER_YEAR)
        return returns.cov() * TRADING_DAYS_PER_YEAR

    def _min_cvar(self, symbols: list[str], max_weight: float, min_weight: float) -> pd.Series:
        """CVaR needs tail days, so it looks back further than the covariance window (up to 1000 sessions)."""
        from risk.ewma_evt_var import VaRConfig, filtered_scenarios
        config = VaRConfig.load()
        prices = pd.DataFrame({s: self._price_series_in_usd(s) if self.normalize_currency else get_price_series(self.db, s)
                               for s in symbols})
        returns = prices.dropna().pct_change().dropna()
        try:
            return min_cvar(filtered_scenarios(returns, config.decay, config.window), symbols, 0.05, max_weight, min_weight)
        except ValueError as exc:
            raise InsufficientDataError(str(exc)) from exc

    def _price_series_in_usd(self, symbol: str) -> pd.Series:
        """Symbol's price series, converted to USD if it isn't already.
        Only called when normalize_currency=True."""
        price_series = get_price_series(self.db, symbol)
        currency = infer_currency(symbol)
        if currency == "USD" or price_series.empty:
            return price_series
        fx_series = get_price_series(self.db, usd_fx_ticker(currency))
        if fx_series.empty:
            raise InsufficientDataError(
                f"{symbol} is priced in {currency} but no FX rate history is stored for "
                f"'{usd_fx_ticker(currency)}'. Collect it first: "
                f"python scripts/collect_prices.py {usd_fx_ticker(currency)} --start <date> --end <date>"
            )
        return convert_to_usd(price_series, currency, fx_series)

    def _covariance_matrix(self, symbols: list[str]) -> pd.DataFrame:
        if not self.normalize_currency:
            corr_engine = CorrelationEngine(self.db, window_days=self.correlation_window_days)
            returns_df = corr_engine.build_returns_matrix(symbols)
            if returns_df.empty:
                return pd.DataFrame()
            return self._cov(returns_df)

        # Currency-aware path: same alignment logic as
        # CorrelationEngine.build_returns_matrix (log returns, union of
        # dates, trailing window), but built from USD-CONVERTED prices so
        # covariance reflects real FX-adjusted co-movement, not each
        # symbol's local-currency-only returns.
        non_usd = [s for s in symbols if infer_currency(s) != "USD"]
        if non_usd:
            logger.info(
                "PortfolioEngine: converting %s to USD for covariance (normalize_currency=True). "
                "Expected returns still use each symbol's LOCAL-currency forecast as a proxy for its "
                "USD return — this assumes flat FX over the forecast horizon, see this engine's docstring.",
                non_usd,
            )
        series_dict = {}
        for symbol in symbols:
            usd_prices = self._price_series_in_usd(symbol)
            if usd_prices.empty:
                continue
            series_dict[symbol] = compute_log_returns(usd_prices)
        if not series_dict:
            return pd.DataFrame()
        returns_df = pd.DataFrame(series_dict).sort_index().tail(self.correlation_window_days)
        return self._cov(returns_df)

    def construct(
        self,
        symbols: list[str],
        method: str = "max_sharpe",
        forecast_model: str = DEFAULT_FORECAST_MODEL,
        max_weight: float = 1.0,
        min_weight: float = 0.0,
    ) -> dict:
        """Pure compute — does not write to the database. Returns weights
        plus the portfolio-level metrics implied by them. Raises
        InsufficientDataError (not a silent empty/zero result) if fewer
        than 2 symbols end up with usable data, since a 1-asset "portfolio"
        isn't a meaningful optimization result for any strategy except
        equal_weight."""
        if method not in STRATEGIES:
            raise ValueError(f"Unknown method '{method}'. Available: {sorted(STRATEGIES)}")

        expected_returns = self._expected_returns(symbols, forecast_model)
        usable_symbols = list(expected_returns.index)

        cov_matrix = self._covariance_matrix(usable_symbols)
        # A symbol can have a forecast but too little/misaligned price
        # history for the covariance window (min_overlap guard inside
        # CorrelationEngine) — narrow usable_symbols to the intersection,
        # and log which fell out this second time so it isn't a silent drop.
        cov_symbols = list(cov_matrix.columns)
        dropped = set(usable_symbols) - set(cov_symbols)
        if dropped:
            logger.warning(
                "PortfolioEngine: %s had a forecast but insufficient price history for the "
                "%s-day covariance window — excluded", sorted(dropped), self.correlation_window_days,
            )
        usable_symbols = [s for s in usable_symbols if s in cov_symbols]

        if len(usable_symbols) < 2:
            raise InsufficientDataError(
                f"Only {len(usable_symbols)} symbol(s) had both a '{forecast_model}' forecast and enough "
                f"price history — need at least 2 for a real allocation. Usable: {usable_symbols}"
            )

        expected_returns = expected_returns.reindex(usable_symbols)
        cov_matrix = cov_matrix.reindex(index=usable_symbols, columns=usable_symbols)

        strategy_fn = STRATEGIES[method]
        if method == "equal_weight":
            weights = strategy_fn(usable_symbols)
        elif method == "min_variance" or method == "risk_parity":
            weights = strategy_fn(cov_matrix, max_weight=max_weight, min_weight=min_weight)
        elif method == "min_cvar":
            weights = self._min_cvar(usable_symbols, max_weight, min_weight)
        else:  # max_sharpe
            weights = strategy_fn(
                expected_returns, cov_matrix, risk_free_rate=self.risk_free_rate_annual,
                max_weight=max_weight, min_weight=min_weight,
            )

        return {
            "method": method,
            "forecast_model": forecast_model,
            "weights": weights,
            "expected_returns": expected_returns,
            "excluded_symbols": sorted(set(symbols) - set(usable_symbols)),
            "portfolio_expected_return": portfolio_expected_return(weights, expected_returns),
            "portfolio_volatility": portfolio_volatility(weights, cov_matrix),
            "portfolio_sharpe": portfolio_sharpe(weights, expected_returns, cov_matrix, self.risk_free_rate_annual),
            "weight_concentration_hhi": weight_concentration_hhi(weights),
        }

    def compute_and_store(
        self,
        symbols: list[str],
        method: str = "max_sharpe",
        forecast_model: str = DEFAULT_FORECAST_MODEL,
        max_weight: float = 1.0,
        min_weight: float = 0.0,
        as_of_date: date_type | None = None,
    ) -> dict:
        result = self.construct(symbols, method, forecast_model, max_weight, min_weight)
        as_of = as_of_date or date_type.today()

        existing_rows = self.db.query(PortfolioAllocation).filter_by(method=method, as_of_date=as_of).all()
        existing_by_symbol = {r.symbol: r for r in existing_rows}

        for symbol, weight in result["weights"].items():
            expected_return = float(result["expected_returns"][symbol])
            existing = existing_by_symbol.get(symbol)
            if existing:
                existing.weight = float(weight)
                existing.expected_return = expected_return
            else:
                self.db.add(
                    PortfolioAllocation(
                        method=method, as_of_date=as_of, symbol=symbol,
                        weight=float(weight), expected_return=expected_return,
                    )
                )
        self.db.commit()
        result["as_of_date"] = as_of
        result["n_stored"] = len(result["weights"])
        return result