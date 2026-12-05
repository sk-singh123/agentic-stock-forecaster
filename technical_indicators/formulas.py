"""
Pure technical indicator calculations, all pandas-based.

Every function takes pd.Series (or several, for indicators needing
high/low/close) indexed by date ascending, and returns a pd.Series
aligned to the same index. No DB access, no network — unit-tested
directly with hand-built series.

All windows here are causal by construction (pandas .rolling()/.ewm()
without center=True): the value at index i depends only on data at
indices <= i, never future data.
"""

import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average. NaN for the first `window - 1` points (not enough history)."""
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average — weights recent points more heavily than sma()."""
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """
    Relative Strength Index (0-100). >70 conventionally "overbought",
    <30 "oversold" — screening/agent logic interprets these, this function
    just computes the number.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss
    result = 100 - (100 / (1 + rs))
    # avg_loss == 0 (pure uptrend in the window) -> RS is inf -> formula above already
    # gives 100 correctly via the (100/(1+inf))->0 limit, but guard explicitly for clarity/safety.
    result = result.where(avg_loss != 0, 100.0)
    return result


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (macd_line, signal_line, histogram)."""
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, min_periods=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def bollinger_bands(
    close: pd.Series, window: int = 20, num_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (upper_band, middle_band [=sma], lower_band)."""
    mid = sma(close, window)
    std = close.rolling(window=window, min_periods=window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return upper, mid, lower


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average True Range — volatility measure accounting for gaps between days."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    df must be indexed by date (ascending) with columns: high, low, close.
    Returns a DataFrame, same index, one column per indicator.
    """
    close, high, low = df["close"], df["high"], df["low"]
    macd_line, macd_signal, macd_hist = macd(close)
    boll_upper, boll_mid, boll_lower = bollinger_bands(close)

    return pd.DataFrame(
        {
            "sma_20": sma(close, 20),
            "sma_50": sma(close, 50),
            "sma_200": sma(close, 200),
            "ema_12": ema(close, 12),
            "ema_26": ema(close, 26),
            "rsi_14": rsi(close, 14),
            "macd_line": macd_line,
            "macd_signal": macd_signal,
            "macd_histogram": macd_hist,
            "bollinger_upper": boll_upper,
            "bollinger_mid": boll_mid,
            "bollinger_lower": boll_lower,
            "atr_14": atr(high, low, close, 14),
        },
        index=df.index,
    )


INDICATOR_NAMES = {
    "sma_20", "sma_50", "sma_200", "ema_12", "ema_26", "rsi_14",
    "macd_line", "macd_signal", "macd_histogram",
    "bollinger_upper", "bollinger_mid", "bollinger_lower", "atr_14",
}