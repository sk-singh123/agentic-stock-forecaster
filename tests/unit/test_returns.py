import numpy as np
import pandas as pd
import pytest

from correlation.returns import compute_log_returns


def test_log_returns_basic_value():
    prices = pd.Series([100.0, 110.0], index=pd.date_range("2026-01-01", periods=2))
    returns = compute_log_returns(prices)
    assert returns.iloc[0] == pytest.approx(np.log(110.0 / 100.0))


def test_log_returns_drops_first_nan():
    prices = pd.Series([100.0, 105.0, 110.0], index=pd.date_range("2026-01-01", periods=3))
    returns = compute_log_returns(prices)
    assert len(returns) == 2  # one fewer than prices — no prior price for day 1
    assert not returns.isna().any()


def test_log_returns_of_doubling_price_is_ln2():
    prices = pd.Series([50.0, 100.0], index=pd.date_range("2026-01-01", periods=2))
    returns = compute_log_returns(prices)
    assert returns.iloc[0] == pytest.approx(np.log(2))