"""
Multi-currency support for combining symbols from different exchanges
(e.g. US tickers priced in USD alongside NSE/BSE-listed Indian tickers
priced in INR) into a single portfolio.

WHY THIS MODULE EXISTS: returns (percentage changes) are already
unitless, so naively mixing USD-return and INR-return series into one
covariance matrix doesn't produce an obvious scale error — it produces a
QUIETLY WRONG one. A USD-based investor holding an NSE stock is actually
exposed to (1 + local INR return) * (1 + INR/USD FX change) - 1, not
just the local-currency return. Skipping FX conversion doesn't crash
anything; every downstream covariance/volatility number just silently
omits real currency risk and co-movement.

SCOPE: this handles the HISTORICAL/REALIZED side (covariance, which
needs actual FX-adjusted historical co-movement) correctly. It does NOT
attempt to forecast FX rates — PortfolioEngine's expected-return
calculation (from stored price forecasts) uses each symbol's
LOCAL-CURRENCY forecasted return as a proxy for its base-currency
return, which implicitly assumes FX stays flat over the forecast
horizon. That's a standard, honestly-stated simplifying assumption, not
a full currency-aware return forecast — see PortfolioEngine's docstring
for exactly where this applies.

Currency is inferred from ticker SUFFIX conventions (yfinance's own
convention, which this project already relies on for price collection):
    .NS / .BO   -> NSE / BSE (India)  -> INR
    (no suffix) -> standard US ticker -> USD
Extend SUFFIX_CURRENCY_MAP for other exchanges (.L London -> GBP, .T
Tokyo -> JPY, etc.) as needed — deliberately scoped to US+India here
since that's what was asked for, not a claim of universal coverage.
"""

import pandas as pd

SUFFIX_CURRENCY_MAP: dict[str, str] = {
    ".NS": "INR",  # NSE
    ".BO": "INR",  # BSE
}
DEFAULT_CURRENCY = "USD"


def infer_currency(symbol: str) -> str:
    for suffix, currency in SUFFIX_CURRENCY_MAP.items():
        if symbol.endswith(suffix):
            return currency
    return DEFAULT_CURRENCY


def usd_fx_ticker(currency: str) -> str:
    """The yfinance ticker for 'units of `currency` per 1 USD' — e.g.
    usd_fx_ticker('INR') == 'USDINR=X' (~83, meaning 1 USD buys ~83 INR).
    This is the actively-quoted, liquid convention on Yahoo Finance for
    most currencies against the dollar; the reverse pairs (e.g. INRUSD=X)
    are often thinly quoted or missing, so conversion always pivots
    through this direction rather than trying to fetch the reverse directly."""
    if currency == "USD":
        raise ValueError("USD has no FX rate against itself")
    return f"USD{currency}=X"


def convert_to_usd(price_series: pd.Series, currency: str, usd_fx_rate_series: pd.Series) -> pd.Series:
    """Convert a price series FROM `currency` TO USD.

    usd_fx_rate_series must be quoted as usd_fx_ticker(currency) would be
    (units of `currency` per 1 USD) — dividing a local-currency price by
    that rate gives the USD-equivalent price.

    FX rates are forward-filled onto the price series' exact dates (FX
    markets trade on a different holiday calendar than any given equity
    exchange, so exact-date alignment would drop valid days for no good
    reason) — but raises if forward-fill still leaves a gap, rather than
    silently producing a NaN or a stale rate from months prior with no warning.
    """
    if currency == "USD":
        return price_series
    aligned_fx = usd_fx_rate_series.reindex(price_series.index).ffill()
    missing = aligned_fx[aligned_fx.isna()]
    if not missing.empty:
        raise ValueError(
            f"No USD/{currency} FX rate available (even after forward-fill) for "
            f"{len(missing)} date(s), earliest missing: {missing.index[0]}. "
            f"Collect more FX history, e.g.: "
            f"python scripts/collect_prices.py {usd_fx_ticker(currency)} --start <earlier date> --end <today>"
        )
    return price_series / aligned_fx