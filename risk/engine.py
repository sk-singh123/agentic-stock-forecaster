"""
RiskEngine: computes per-symbol risk metrics over a trailing window
(default 252 trading days — a longer window than Phase 9's correlation
window, since tail-risk estimation needs more history to have observed
enough "bad days" to be meaningful) plus portfolio-level concentration
risk built on Phase 9's stored correlations.
"""

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from correlation.returns import compute_log_returns
from database.models.correlation import StockCorrelation
from database.models.risk_metric import RiskMetric
from database.queries import get_price_series
from risk import metrics

RISK_METRIC_NAMES = {"volatility", "max_drawdown", "var_95", "cvar_95", "sharpe_ratio", "beta"}

MIN_OBSERVATIONS = 20  # same "don't trust a statistic from too few points" discipline as Phase 9


class RiskEngine:
    def __init__(
        self,
        db: Session,
        window_days: int = 252,
        risk_free_rate_annual: float = 0.04,
        benchmark_symbol: str = "SPY",
    ):
        self.db = db
        self.window_days = window_days
        self.risk_free_rate_annual = risk_free_rate_annual
        self.benchmark_symbol = benchmark_symbol

    def _windowed_returns_from_prices(self, prices: pd.Series) -> pd.Series:
        if prices.empty:
            return pd.Series(dtype=float)
        return compute_log_returns(prices).tail(self.window_days)

    def _windowed_returns(self, symbol: str) -> pd.Series:
        return self._windowed_returns_from_prices(get_price_series(self.db, symbol))

    def compute_for_symbol(self, symbol: str, prices: pd.Series | None = None) -> dict[str, float]:
        """`prices` can be passed in by a caller that already has the full series (e.g.
        compute_and_store below) to avoid re-querying the same symbol's price history
        from the database more than once."""
        if prices is None:
            prices = get_price_series(self.db, symbol)

        returns = self._windowed_returns_from_prices(prices)
        if len(returns) < MIN_OBSERVATIONS:
            return {}

        windowed_prices = prices.tail(self.window_days + 1)

        results: dict[str, float] = {
            "volatility": metrics.annualized_volatility(returns),
            "max_drawdown": metrics.max_drawdown(windowed_prices),
            "var_95": metrics.historical_var(returns, confidence=0.95),
            "cvar_95": metrics.historical_cvar(returns, confidence=0.95),
        }

        sharpe = metrics.sharpe_ratio(returns, self.risk_free_rate_annual)
        if sharpe is not None:
            results["sharpe_ratio"] = sharpe

        if symbol != self.benchmark_symbol:
            benchmark_returns = self._windowed_returns(self.benchmark_symbol)
            if not benchmark_returns.empty:
                b = metrics.beta(returns, benchmark_returns)
                if b is not None:
                    results["beta"] = b

        return results

    def compute_and_store(self, symbol: str) -> int:
        """Optimization: the symbol's price series is fetched once and reused for both
        the metric computation and the as_of_date lookup (previously fetched 2-3 times
        for the same symbol across this call), and existing RiskMetric rows are
        batch-loaded in one query instead of one existence-check SELECT per metric."""
        prices = get_price_series(self.db, symbol)
        results = self.compute_for_symbol(symbol, prices=prices)
        if not results or prices.empty:
            return 0

        as_of_date = prices.index.max()
        existing_rows = (
            self.db.query(RiskMetric)
            .filter_by(symbol=symbol, as_of_date=as_of_date, window_days=self.window_days)
            .all()
        )
        existing_by_name = {r.metric_name: r for r in existing_rows}

        count = 0
        for metric_name, value in results.items():
            self._upsert(symbol, as_of_date, metric_name, value, existing_by_name)
            count += 1
        self.db.commit()
        return count

    def compute_portfolio_concentration(self, symbols: list[str], correlation_window_days: int = 90) -> float | None:
        """Average pairwise correlation across `symbols`, using Phase 9's stored StockCorrelation rows.
        Higher = less diversification benefit from holding this set together.

        Bug fixed here: the matrix used to start as np.eye(n), meaning every
        pair with NO stored correlation silently read as an off-diagonal 0.0
        ("these move in exactly zero relation to each other") rather than
        "unknown" — a specific, false claim standing in for missing data,
        not a neutral default. It now starts as all-NaN off-diagonal, so a
        pair that was never computed (compute_correlations.py not yet run
        for that combination) is correctly excluded from the average via
        average_pairwise_correlation's existing np.nanmean, instead of
        silently dragging the result toward zero."""
        n = len(symbols)
        if n < 2:
            return None

        matrix = pd.DataFrame(np.full((n, n), np.nan), index=symbols, columns=symbols)
        for symbol in symbols:
            matrix.loc[symbol, symbol] = 1.0  # doesn't affect the result (off-diagonal only) — .loc assignment
            # is safe under pandas' copy-on-write (default since pandas 3.0), unlike mutating
            # matrix.values in place via np.fill_diagonal, which assumes a writable view that
            # pandas no longer guarantees.
        symbol_set = set(symbols)
        rows = (
            self.db.query(StockCorrelation)
            .filter(StockCorrelation.window_days == correlation_window_days)
            .all()
        )
        for r in rows:
            if r.symbol_a in symbol_set and r.symbol_b in symbol_set:
                matrix.loc[r.symbol_a, r.symbol_b] = r.correlation
                matrix.loc[r.symbol_b, r.symbol_a] = r.correlation

        return metrics.average_pairwise_correlation(matrix)

    def _upsert(self, symbol: str, as_of_date, metric_name: str, value: float, existing_by_name: dict | None = None) -> None:
        if metric_name not in RISK_METRIC_NAMES:
            raise ValueError(f"'{metric_name}' is not a recognized risk metric")

        if existing_by_name is None:
            existing_by_name = {}
        existing = existing_by_name.get(metric_name)
        if existing:
            existing.value = value
        else:
            new_row = RiskMetric(
                symbol=symbol,
                as_of_date=as_of_date,
                window_days=self.window_days,
                metric_name=metric_name,
                value=value,
            )
            self.db.add(new_row)
            existing_by_name[metric_name] = new_row