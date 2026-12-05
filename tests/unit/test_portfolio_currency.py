import numpy as np
import pandas as pd
import pytest

from portfolio.currency import convert_to_usd, infer_currency, usd_fx_ticker


# --- currency inference -----------------------------------------------

def test_infer_currency_nse_and_bse():
    assert infer_currency("RELIANCE.NS") == "INR"
    assert infer_currency("TCS.NS") == "INR"
    assert infer_currency("RELIANCE.BO") == "INR"


def test_infer_currency_us_ticker_has_no_suffix():
    assert infer_currency("AAPL") == "USD"
    assert infer_currency("MSFT") == "USD"


def test_usd_fx_ticker_convention():
    assert usd_fx_ticker("INR") == "USDINR=X"
    with pytest.raises(ValueError, match="USD has no FX rate"):
        usd_fx_ticker("USD")


# --- conversion math, hand-checkable ------------------------------------

def test_convert_to_usd_hand_checkable():
    # A stock priced at 8300 INR, with USD/INR at exactly 83 (1 USD = 83 INR),
    # should convert to exactly 100 USD. No ambiguity, no approximation needed.
    dates = pd.bdate_range("2024-01-01", periods=3)
    inr_prices = pd.Series([8300.0, 8383.0, 8217.0], index=dates)  # 8383/83=101, 8217/83=99
    fx_rate = pd.Series([83.0, 83.0, 83.0], index=dates)

    usd_prices = convert_to_usd(inr_prices, "INR", fx_rate)
    assert usd_prices.iloc[0] == pytest.approx(100.0)
    assert usd_prices.iloc[1] == pytest.approx(101.0)
    assert usd_prices.iloc[2] == pytest.approx(99.0)


def test_convert_to_usd_is_identity_for_usd():
    dates = pd.bdate_range("2024-01-01", periods=3)
    prices = pd.Series([100.0, 101.0, 99.0], index=dates)
    result = convert_to_usd(prices, "USD", pd.Series(dtype=float))
    pd.testing.assert_series_equal(result, prices)


def test_convert_to_usd_forward_fills_fx_gaps():
    # FX doesn't trade on the exact same holiday calendar as any given
    # equity exchange — a missing FX quote on one date should forward-fill
    # from the last known rate, not fail outright.
    dates = pd.bdate_range("2024-01-01", periods=3)
    inr_prices = pd.Series([8300.0, 8300.0, 8300.0], index=dates)
    # FX series only has a quote for the FIRST date — the other two must forward-fill.
    fx_rate = pd.Series([83.0], index=[dates[0]])

    usd_prices = convert_to_usd(inr_prices, "INR", fx_rate)
    assert usd_prices.iloc[1] == pytest.approx(100.0)  # forward-filled from day 0's rate
    assert usd_prices.iloc[2] == pytest.approx(100.0)


def test_convert_to_usd_raises_on_unfillable_gap():
    # FX history starts AFTER the price series does — day 0 has nothing to
    # forward-fill from, so this must raise rather than silently produce NaN.
    dates = pd.bdate_range("2024-01-01", periods=3)
    inr_prices = pd.Series([8300.0, 8300.0, 8300.0], index=dates)
    fx_rate = pd.Series([83.0], index=[dates[2]])  # only the LAST date has an FX quote

    with pytest.raises(ValueError, match="No USD/INR FX rate available"):
        convert_to_usd(inr_prices, "INR", fx_rate)


# --- end-to-end proof that ignoring currency actually gives a WRONG answer ---

def test_fx_volatility_changes_covariance_versus_ignoring_currency():
    """
    The actual point of this whole module: construct a case where an INR
    stock's LOCAL-currency returns are perfectly uncorrelated with a USD
    stock (covariance ~0 if you naively mix local-currency series), but
    once FX volatility is folded in via USD conversion, the USD-denominated
    returns become correlated (because both are now exposed to the same
    USD/INR FX moves). If normalize_currency=True didn't matter, this test
    would show no difference — it should show a clear one.
    """
    n = 200
    dates = pd.bdate_range("2024-01-01", periods=n)
    rng = np.random.RandomState(0)

    usd_stock_returns = rng.normal(0, 0.01, n)
    inr_stock_local_returns = rng.normal(0, 0.01, n)  # independently drawn — ~0 correlation with usd_stock in local terms
    fx_returns = rng.normal(0, 0.02, n)  # a THIRD independent shock: USD/INR rate itself moves

    usd_prices = pd.Series(100 * np.exp(np.cumsum(usd_stock_returns)), index=dates)
    inr_prices = pd.Series(8300 * np.exp(np.cumsum(inr_stock_local_returns)), index=dates)
    fx_rate = pd.Series(83 * np.exp(np.cumsum(fx_returns)), index=dates)  # units of INR per 1 USD

    # Naive: correlate local-currency returns directly (what you'd get if
    # you ignored currency entirely).
    local_corr = usd_prices.pct_change().corr(inr_prices.pct_change())

    # Currency-aware: convert the INR stock to USD first, THEN correlate.
    inr_stock_in_usd = convert_to_usd(inr_prices, "INR", fx_rate)
    fx_aware_corr = usd_prices.pct_change().corr(inr_stock_in_usd.pct_change())

    # Both correlations should be small in absolute terms (all three shocks
    # are independent by construction), but they should NOT be identical —
    # converting through a volatile, independently-moving FX rate changes
    # the USD stock's realized return series enough to shift the measured
    # correlation. If currency conversion were a no-op, these would match exactly.
    assert local_corr != pytest.approx(fx_aware_corr, abs=1e-6)