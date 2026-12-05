"""
Multi-period performance scoring: ranks a candidate by its annualized
return over several historical windows (10y, 5y, 3y, 1y by default), not
just one — a stock that's up over 1 year but has been flat for a decade
looks very different from one that's been strong across every window, and
this is meant to surface that distinction rather than collapse it into a
single number that hides it.

MISSING WINDOWS ARE EXCLUDED, NOT ZERO-FILLED: a newly-listed stock
without 10 years of history doesn't get penalized with a fabricated 0%
return for that window — that window is simply absent from its score,
and `n_windows_available` reports exactly how many of the requested
windows it actually had enough history for. Comparing a stock scored on
1 window against one scored on 4 is a real caveat worth surfacing, not
hiding — see UniverseBuilder's usage of this for how it's surfaced.

COMPOSITE SCORE IS AN EQUAL-WEIGHTED AVERAGE of whichever annualized
returns are available — a simple, stated-as-such default, not a
validated or backtested weighting scheme (same honesty convention as
factors/engine.py's category weights and portfolio's default optimizer
weights). Pass custom `window_weights` to weight recent performance more
or less heavily if you have a reason to.
"""

import numpy as np

from database.queries import get_price_series

TRADING_DAYS_PER_YEAR = 252
DEFAULT_WINDOWS_YEARS = [10, 5, 3, 1]


def compute_multi_period_returns(db, symbol: str, windows_years: list[int] | None = None) -> dict:
    """Returns {"AAPL": {"10y": 0.24, "5y": 0.31, "3y": 0.18, "1y": 0.12}}
    style dict of ANNUALIZED (CAGR-style) returns per window, only for
    windows with enough price history — plus `n_windows_available` and
    `n_windows_requested` for transparency about data coverage."""
    windows_years = windows_years or DEFAULT_WINDOWS_YEARS
    prices = get_price_series(db, symbol)

    returns_by_window: dict[str, float] = {}
    for years in windows_years:
        window_days = years * TRADING_DAYS_PER_YEAR
        if len(prices) <= window_days:
            continue  # not enough history for this window — excluded, not fabricated
        start_price = prices.iloc[-1 - window_days]
        end_price = prices.iloc[-1]
        if start_price <= 0:
            continue  # guard against a bad/zero historical price corrupting the ratio
        annualized_return = float((end_price / start_price) ** (1 / years) - 1)
        returns_by_window[f"{years}y"] = annualized_return

    return {
        "symbol": symbol,
        "returns_by_window": returns_by_window,
        "n_windows_available": len(returns_by_window),
        "n_windows_requested": len(windows_years),
    }


def composite_performance_score(returns_by_window: dict[str, float], window_weights: dict[str, float] | None = None) -> float | None:
    """Equal-weighted average of whichever windows are present, unless
    window_weights explicitly overrides that. None (not 0.0) if no windows
    are available at all — a stock with zero usable history contributes
    no signal, it isn't scored as 'flat performance.'"""
    if not returns_by_window:
        return None
    if window_weights is None:
        return float(np.mean(list(returns_by_window.values())))
    weighted_sum, total_weight = 0.0, 0.0
    for window, value in returns_by_window.items():
        w = window_weights.get(window, 1.0)
        weighted_sum += w * value
        total_weight += w
    if total_weight <= 0:
        raise ValueError("window_weights sum to zero (or less) for the available windows — cannot compute a weighted average")
    return weighted_sum / total_weight