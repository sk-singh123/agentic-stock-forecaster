"""
Curated country -> sector -> candidate-symbol universe, for the top-down
workflow: pick a country, get sector-diversified candidates, choose how
many per sector, rank by multi-period performance, select the top N.

HONEST LIMITATION, stated up front: this is NOT a live index-constituent
feed (e.g. "every stock in the S&P 500 today"). There's no free, reliable
source for that this project uses anywhere else either — every watchlist
in this codebase (see config/watchlists.py) is a curated seed list of
well-known, liquid, data-quality-good large caps, not a comprehensive or
auto-updating universe. This file extends that same pattern, organized by
sector, rather than pretending to be something more automated than it is.

Sector labels are informal groupings for diversification purposes, not
pulled from a formal classification standard (e.g. GICS) — this project
doesn't collect sector metadata anywhere (a real, known gap — see
factors/engine.py's docstring on sector-neutralization being out of scope
for the same reason). Good enough to ensure "not all 10 picks are the same
industry," not precise enough for a formal sector-neutral factor model.

Extend this dict to add more countries/sectors/candidates as needed —
that's expected, not a limitation. Currently covers US and India (NSE),
matching the multi-currency support already built.
"""

MARKET_UNIVERSE: dict[str, dict[str, list[str]]] = {
    "US": {
        "Technology": ["AAPL", "MSFT", "GOOGL", "NVDA", "AVGO", "ORCL"],
        "Financials": ["JPM", "BAC", "WFC", "GS", "MS", "SCHW"],
        "Healthcare": ["JNJ", "UNH", "PFE", "ABBV", "MRK", "LLY"],
        "Consumer Staples": ["KO", "PG", "PEP", "WMT", "COST", "CL"],
        "Energy": ["XOM", "CVX", "COP", "SLB", "EOG", "PSX"],
        "Industrials": ["CAT", "HON", "UPS", "BA", "GE", "LMT"],
        "Consumer Discretionary": ["AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX"],
        "Communication Services": ["GOOGL", "META", "NFLX", "DIS", "CMCSA", "T"],
    },
    "India": {
        "IT Services": ["TCS.NS", "INFY.NS", "HCLTECH.NS", "WIPRO.NS", "TECHM.NS"],
        "Banking": ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "KOTAKBANK.NS", "AXISBANK.NS"],
        "Energy": ["RELIANCE.NS", "ONGC.NS", "IOC.NS", "BPCL.NS"],
        "Consumer Staples": ["HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS", "BRITANNIA.NS"],
        # TATAMOTORS.NS dropped Dec 2026: Yahoo returns "Quote not found" after the 2025 demerger renamed it.
        "Automobiles": ["MARUTI.NS", "M&M.NS", "BAJAJ-AUTO.NS"],
        "Pharmaceuticals": ["SUNPHARMA.NS", "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS"],
    },
}

# Metadata is explicit so adding a country requires an exchange calendar,
# currency and reference benchmark, not just a list of tickers.
MARKET_METADATA = {
    "US": {"calendar": "NYSE", "currency": "USD", "benchmark": "SPY", "universe_type": "curated"},
    "India": {"calendar": "NSE", "currency": "INR", "benchmark": "^NSEI", "universe_type": "curated"},
}


def available_countries() -> list[str]:
    return sorted(MARKET_UNIVERSE)


def sectors_for(country: str) -> list[str]:
    if country not in MARKET_UNIVERSE:
        raise ValueError(f"Unknown country '{country}'. Available: {available_countries()}")
    return sorted(MARKET_UNIVERSE[country])


def candidates_for(country: str, sector: str) -> list[str]:
    if country not in MARKET_UNIVERSE:
        raise ValueError(f"Unknown country '{country}'. Available: {available_countries()}")
    if sector not in MARKET_UNIVERSE[country]:
        raise ValueError(f"Unknown sector '{sector}' for {country}. Available: {sectors_for(country)}")
    return list(MARKET_UNIVERSE[country][sector])


def all_candidates(country: str) -> list[str]:
    """Every symbol across every sector for a country — flat, de-duplicated
    (a symbol like GOOGL genuinely straddles Technology and Communication
    Services in real life; de-duplication here is for data-collection
    purposes, not a claim about which sector it 'really' belongs to)."""
    if country not in MARKET_UNIVERSE:
        raise ValueError(f"Unknown country '{country}'. Available: {available_countries()}")
    seen: dict[str, None] = {}
    for symbols in MARKET_UNIVERSE[country].values():
        for s in symbols:
            seen[s] = None
    return list(seen)
