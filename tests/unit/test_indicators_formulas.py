import numpy as np
import pandas as pd
import pytest

from technical_indicators import formulas


def _dates(n):
    return pd.date_range("2026-01-01", periods=n, freq="D")


def test_sma_basic_value():
    s = pd.Series([1, 2, 3, 4, 5], index=_dates(5))
    result = formulas.sma(s, window=3)
    assert pd.isna(result.iloc[0])
    assert pd.isna(result.iloc[1])
    assert result.iloc[2] == 2.0  # mean(1,2,3)
    assert result.iloc[4] == 4.0  # mean(3,4,5)


def test_sma_warmup_period_is_nan_not_zero():
    s = pd.Series(range(1, 11), index=_dates(10))
    result = formulas.sma(s, window=5)
    assert result.iloc[:4].isna().all()
    assert not result.iloc[4:].isna().any()


def test_ema_reacts_faster_than_sma_to_recent_change():
    # Flat then a jump — EMA should move toward the jump faster than SMA
    s = pd.Series([10.0] * 20 + [50.0] * 5, index=_dates(25))
    sma_result = formulas.sma(s, window=10)
    ema_result = formulas.ema(s, span=10)
    assert ema_result.iloc[-1] > sma_result.iloc[-1]


def test_rsi_is_100_for_pure_uptrend():
    s = pd.Series(range(1, 30), index=_dates(29))  # strictly increasing, no losses ever
    result = formulas.rsi(s, window=14)
    assert result.iloc[-1] == pytest.approx(100.0)


def test_rsi_is_0_for_pure_downtrend():
    s = pd.Series(range(30, 1, -1), index=_dates(29))  # strictly decreasing, no gains ever
    result = formulas.rsi(s, window=14)
    assert result.iloc[-1] == pytest.approx(0.0)


def test_rsi_bounded_between_0_and_100():
    np.random.seed(42)
    s = pd.Series(100 + np.cumsum(np.random.randn(100)), index=_dates(100))
    result = formulas.rsi(s, window=14).dropna()
    assert (result >= 0).all() and (result <= 100).all()


def test_macd_line_equals_ema_fast_minus_ema_slow():
    s = pd.Series(100 + np.arange(60) * 0.5, index=_dates(60))
    macd_line, signal_line, histogram = formulas.macd(s, fast=12, slow=26, signal=9)
    expected_line = formulas.ema(s, 12) - formulas.ema(s, 26)
    pd.testing.assert_series_equal(macd_line, expected_line)
    # histogram is exactly line minus signal, by construction
    pd.testing.assert_series_equal(histogram, macd_line - signal_line)


def test_bollinger_bands_upper_above_lower():
    np.random.seed(1)
    s = pd.Series(100 + np.cumsum(np.random.randn(50)), index=_dates(50))
    upper, mid, lower = formulas.bollinger_bands(s, window=20)
    valid = mid.notna()
    assert (upper[valid] >= mid[valid]).all()
    assert (mid[valid] >= lower[valid]).all()


def test_atr_is_nonnegative():
    dates = _dates(30)
    high = pd.Series(105 + np.random.RandomState(0).rand(30) * 5, index=dates)
    low = high - 3
    close = high - 1.5
    result = formulas.atr(high, low, close, window=14).dropna()
    assert (result >= 0).all()


def test_indicators_are_causal_no_lookahead():
    """
    Changing tomorrow's price must NOT change today's already-computed
    indicator values — this is the core lookahead-bias guarantee.
    """
    dates = _dates(60)
    close = pd.Series(100 + np.arange(60) * 0.3, index=dates)
    df = pd.DataFrame({"high": close + 1, "low": close - 1, "close": close})

    result_before = formulas.compute_all_indicators(df)

    df_modified = df.copy()
    df_modified.loc[dates[-1], "close"] = 99999.0  # wildly change only the LAST day

    result_after = formulas.compute_all_indicators(df_modified)

    # Every row except the last must be identical
    pd.testing.assert_frame_equal(result_before.iloc[:-1], result_after.iloc[:-1])


def test_compute_all_indicators_returns_expected_columns():
    dates = _dates(60)
    close = pd.Series(100 + np.arange(60) * 0.3, index=dates)
    df = pd.DataFrame({"high": close + 1, "low": close - 1, "close": close})
    result = formulas.compute_all_indicators(df)
    assert set(result.columns) == formulas.INDICATOR_NAMES