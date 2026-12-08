"""Implied-volatility study: no look-ahead, and the option-chain check recovers a known volatility."""

import numpy as np
import pandas as pd
import pytest

from pricing.black_scholes import compare_with_market, price
from research.implied_vol_study import HORIZON, premium_scale, realized_volatility
from scripts.option_chain_check import usable_quotes


@pytest.fixture()
def prices():
    r = np.random.default_rng(0).normal(0, 0.01, 700)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2020-01-01", periods=700))


def test_realized_volatility_is_the_next_21_sessions(prices):
    out = realized_volatility(prices)
    later = np.log(prices).diff().iloc[101:101 + HORIZON]
    assert out.iloc[100] == pytest.approx(np.sqrt((later ** 2).mean() * 252))
    assert out.iloc[-HORIZON:].isna().all() and out.iloc[-HORIZON - 1:].notna().sum() == 1


def test_premium_uses_only_windows_that_have_ended(prices):
    implied = pd.Series(0.2, index=prices.index)
    before = premium_scale(implied, realized_volatility(prices))
    changed = prices.copy()
    changed.iloc[500:] *= np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.05, 200)))
    after = premium_scale(implied, realized_volatility(changed))
    pd.testing.assert_series_equal(before.iloc[:500], after.iloc[:500])
    assert before.iloc[-1] != pytest.approx(after.iloc[-1])


def test_option_chain_check_recovers_the_volatility_and_drops_bad_quotes():
    spot, years, strikes = 100.0, 30 / 365, np.array([85.0, 95.0, 100.0, 105.0, 130.0])

    def chain(kind):
        mid = price(spot, strikes, years, 0.04, 0.25, 0.0, kind)
        return pd.DataFrame({"strike": strikes, "bid": mid * 0.99, "ask": mid * 1.01})

    calls, puts = chain("call"), chain("put")
    calls.loc[calls.strike == 105, "bid"] = 0.0  # nobody is bidding
    quotes = usable_quotes(calls, puts, spot, years)
    assert list(quotes.strike) == [95.0, 100.0] and list(quotes.kind) == ["put", "call"]
    out = compare_with_market(quotes, spot, 0.04, 0.22)
    assert out["implied_volatility"].tolist() == pytest.approx([0.25, 0.25], abs=1e-4)
    assert out["implied_minus_model"].tolist() == pytest.approx([0.03, 0.03], abs=1e-4)
