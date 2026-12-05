"""
Pure return calculations. No DB, no network — pd.Series in, pd.Series out.

We use LOG returns (ln(P_t / P_{t-1})) rather than simple percent returns:
they're additive across time (a useful property for later aggregation) and
the standard convention in quantitative finance for correlation/volatility
work. The difference from percent returns is small for day-to-day moves
but matters at the tails (large moves), which is exactly where correlation
analysis tends to matter most.
"""

import numpy as np
import pandas as pd


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """First value is dropped (no prior price to compare against)."""
    return np.log(prices / prices.shift(1)).dropna()