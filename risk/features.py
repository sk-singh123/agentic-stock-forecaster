"""
Leak-free daily features for the breach model. The row dated t uses nothing after the close of t.

Macro series are lagged one session on top of that: a US close isn't known when Mumbai shuts. Series
that aren't available are left out and listed, never filled in.

Volume features compare each stock's volume with its own recent average. Scaling by shares outstanding
would be better, but the snapshot has no point-in-time share counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from correlation.engine import CorrelationEngine
from risk.ewma_evt_var import ewma_sigma
from risk.metrics import average_pairwise_correlation

MACRO_SERIES = {"india_vix": "^INDIAVIX", "vix": "^VIX", "usd_inr": "USDINR=X", "crude_oil": "CL=F"}
LEVEL_SERIES = ("india_vix", "vix")  # the level matters as well as the change
CORRELATION_WINDOW = 60
MACRO_STALE_DAYS = 14  # an older VIX isn't today's VIX, so it's left out


@dataclass
class FeatureSet:
    x: pd.DataFrame
    returns: pd.Series                         # portfolio return on each row's own date
    next_return: pd.Series                     # portfolio return the next session; NaN on the last row
    missing: dict[str, str] = field(default_factory=dict)


def portfolio_returns(prices: pd.DataFrame, weights: dict[str, float] | pd.Series) -> pd.Series:
    """Daily simple returns of a portfolio rebalanced to fixed weights each day."""
    w = pd.Series(weights, dtype=float)
    complete = prices[w.index].dropna()
    return (complete.pct_change().iloc[1:] @ w).rename("portfolio")


def macro_from_snapshot() -> dict[str, pd.Series]:
    """Whichever macro series the bundled snapshot has. scripts/snapshot_macro.py writes macro.parquet."""
    from analysis import snapshot
    out = {}
    path = snapshot.snapshot_dir() / "macro.parquet"
    if path.exists():
        table = pd.read_parquet(path)
        out = {name: part.set_index("date")["close"] for name, part in table.groupby("series")}
    for name, ticker in MACRO_SERIES.items():
        try:
            out[name] = snapshot.price_frame(ticker)["adj_close"]
        except KeyError:
            continue
    return out


def _average_correlation(returns: pd.DataFrame, window: int = CORRELATION_WINDOW) -> pd.Series:
    engine = CorrelationEngine(None, window_days=window)
    values = [np.nan if i < window else average_pairwise_correlation(engine.compute_correlation_matrix(returns.iloc[i - window:i]))
              for i in range(1, len(returns) + 1)]
    return pd.Series(values, index=returns.index, dtype=float)


def _rolling_beta(asset: pd.Series, factor: pd.Series, window: int = 120) -> pd.Series:
    joined = pd.concat([asset, factor], axis=1, keys=["a", "f"])
    return joined["a"].rolling(window, min_periods=60).cov(joined["f"]) / joined["f"].rolling(window, min_periods=60).var()


def build_features(prices: pd.DataFrame, weights, volumes: pd.DataFrame | None = None, benchmark: pd.Series | None = None,
                   macro: dict[str, pd.Series] | None = None, decay: float = 0.94) -> FeatureSet:
    w = pd.Series(weights, dtype=float)
    w = w[w > 0]
    prices = prices[w.index].dropna()
    stock = prices.pct_change().iloc[1:]
    r = portfolio_returns(prices, w)
    dates = r.index
    value = (1 + r).cumprod()
    missing: dict[str, str] = {}
    x = pd.DataFrame(index=dates)

    # The portfolio itself.
    x["ret_1d"] = r
    for k in (5, 20):
        x[f"ret_{k}d"] = value.pct_change(k)
    x["vol_20d"] = r.rolling(20).std()
    x["ewma_vol"] = ewma_sigma(r.to_numpy(), decay)[1:]  # tomorrow's volatility, known at today's close
    x["vol_ratio_10_60"] = r.rolling(10).std() / r.rolling(60).std()
    x["skew_60d"] = r.rolling(60).skew()
    x["kurtosis_60d"] = r.rolling(60).kurt()
    x["drawdown_252d"] = value / value.rolling(252, min_periods=60).max() - 1
    x["below_high_60d"] = value / value.rolling(60).max() - 1

    # The stocks in it.
    five_day = prices.pct_change(5).reindex(dates)
    stock_vol = stock.rolling(20).std()
    x["stocks_ret_5d_mean"], x["stocks_ret_5d_max"] = five_day.mean(axis=1), five_day.max(axis=1)
    x["stocks_ret_5d_dispersion"] = five_day.std(axis=1)
    x["stocks_vol_mean"], x["stocks_vol_max"] = stock_vol.mean(axis=1), stock_vol.max(axis=1)
    if len(w) > 1:
        x["average_correlation"] = _average_correlation(stock)

    # Exposures.
    if len(w) >= 3:
        # Beta to a winners-minus-losers portfolio of these stocks: top third less bottom third by 12-1 momentum,
        # ranked at the previous close.
        rank = (prices.shift(22) / prices.shift(253) - 1).reindex(dates).rank(axis=1, pct=True)
        winners, losers = stock.where(rank > 2 / 3).mean(axis=1), stock.where(rank <= 1 / 3).mean(axis=1)
        x["momentum_beta"] = _rolling_beta(r, winners - losers)
    if benchmark is not None and len(benchmark.dropna()):
        market = benchmark.dropna().reindex(dates, method="ffill").pct_change()
        x["market_beta"] = _rolling_beta(r, market)
    else:
        missing["market_beta"] = "no benchmark prices"

    # Liquidity.
    if volumes is not None:
        v = volumes.reindex(index=prices.index, columns=w.index).astype(float)
        v = v.where(v > 0)
        # min_periods: one session with no reported volume mustn't blank the next 60.
        short, long = v.rolling(20, min_periods=10).mean(), v.rolling(60, min_periods=30).mean()
        x["volume_vs_20d"] = np.log(v / short).reindex(dates).mean(axis=1).ffill(limit=1)
        x["volume_20d_vs_60d"] = np.log(short / long).reindex(dates).mean(axis=1)
    else:
        missing["volume"] = "no volume data"

    # Macro, one session behind.
    for name, ticker in MACRO_SERIES.items():
        series = (macro or {}).get(name)
        if series is None or series.dropna().empty:
            missing[name] = f"{ticker} is not in this data source"
            continue
        if (dates[-1] - series.dropna().index.max()).days > MACRO_STALE_DAYS:
            missing[name] = f"{ticker} data ends on {series.dropna().index.max().date()}"
            continue
        # Oil closed below zero on 20 April 2020; a percentage change through zero means nothing.
        known = series[series > 0].sort_index().reindex(dates, method="ffill").shift(1)
        x[f"{name}_change"] = known.pct_change(fill_method=None)
        if name in LEVEL_SERIES:
            x[f"{name}_level"] = known

    # Calendar of the next session: the date is known in advance, its return isn't.
    next_day = pd.DatetimeIndex(dates) + pd.offsets.BDay(1)
    x["next_weekday"] = next_day.dayofweek
    x["eia_report_next"] = (next_day.dayofweek == 2).astype(int)

    x = x.replace([np.inf, -np.inf], np.nan)
    return FeatureSet(x, r, r.shift(-1), missing)
