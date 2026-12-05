"""
Predefined symbol universes for running the pipeline (scripts/run_agent.py,
scripts/run_full_pipeline.py) without hand-typing a ticker list every time.

These are chosen for DATA QUALITY and PIPELINE COVERAGE on a compute-constrained
machine (8GB VRAM / 16GB RAM), not as investment recommendations — this project
gives no investment advice, and neither does this file. The selection criteria:

  - Large, liquid, well-covered names: clean/gap-free price history from
    yfinance/Alpha Vantage (matters for ARIMA/NHITS, which need decent
    unbroken history), complete SEC EDGAR XBRL filings (smaller or less-
    followed companies often have missing/inconsistent XBRL tags, which
    shows up as gaps in financial_metrics), and dense Finnhub news coverage
    (matters for news/sentiment — a thinly-covered symbol can return near-
    zero articles, silently leaving that pipeline stage with nothing to show).
  - Deliberate sector spread: correlation/graph_builder is far more
    interesting to look at with a mix of correlated and uncorrelated pairs
    than with N symbols from the same sector, which just produces one dense
    blob of ~0.7-0.9 correlations.
  - A spread of beta/volatility profiles, so risk/engine.py's beta,
    volatility, and Sharpe numbers show real variation instead of
    clustering near 1.0 for everything.
  - Kept small (5-8 symbols) because forecasting_node.py runs the full
    7-model suite sequentially, once per symbol that passes screening —
    total runtime scales roughly linearly with universe size, and NHITS
    (even CPU-only, see forecasting/models/neural_model.py) is the slowest
    of the seven models per symbol.

"demo" is deliberately small and every symbol should comfortably pass most
screening criteria. "demo_extended" is a slightly larger candidate pool for
when you'd rather let screening/screener.py do some of the narrowing for
you (only symbols that pass go on to the expensive forecasting stage).
"""

WATCHLISTS: dict[str, list[str]] = {
    # Five sectors, wide beta range, all with strong data coverage across
    # every source this pipeline touches (yfinance, Alpha Vantage, SEC EDGAR,
    # Finnhub). Good default for exercising every phase end-to-end quickly.
    "demo": ["AAPL", "MSFT", "JPM", "XOM", "KO", "NVDA"],

    # A larger candidate pool spanning more sectors (adds healthcare,
    # industrials, and a second high-beta growth name) — feed this to
    # run_agent.py and let screening/screener.py trim it down naturally,
    # rather than hand-picking exactly which ones pass.
    "demo_extended": [
        "AAPL", "MSFT", "JPM", "XOM", "KO", "NVDA",
        "JNJ", "CAT", "TSLA", "PG", "GOOGL", "V",
    ],

    # SPY itself, for when you want the benchmark's own metrics/forecasts
    # computed too rather than only used as the beta reference point.
    "benchmark_only": ["SPY"],

    # A DIVERSE CANDIDATE UNIVERSE spanning both US and Indian (NSE)
    # exchanges — for feeding to the SCREENER and PortfolioEngine, not a
    # list of stocks being recommended. This project gives no investment
    # advice; "diverse" here means diverse in exchange, currency, sector,
    # and market cap so the screening/ranking/portfolio-construction code
    # has something genuinely varied to work on, not a claim that any of
    # these are individually good buys. Use PortfolioEngine's
    # normalize_currency=True (see portfolio/engine.py) when combining
    # these — USD and INR-denominated symbols must not be mixed into a
    # covariance matrix without currency conversion, see portfolio/currency.py.
    #
    # NSE tickers use yfinance's ".NS" suffix convention. Large, liquid,
    # well-covered names were chosen for the same data-quality reasons as
    # "demo" (clean price history, decent fundamentals coverage via
    # yfinance) — SEC EDGAR (US-only) simply won't have data for these,
    # which is fine since it's opt-in, not the default financials source.
    "global_diverse": [
        # US
        "AAPL", "JPM", "XOM", "KO",
        # NSE (India) — spanning IT services, banking, energy, FMCG
        "TCS.NS", "HDFCBANK.NS", "RELIANCE.NS", "HINDUNILVR.NS",
    ],
}

DEFAULT_WATCHLIST = "demo"


def resolve_watchlist(name: str) -> list[str]:
    if name not in WATCHLISTS:
        available = ", ".join(sorted(WATCHLISTS))
        raise ValueError(f"Unknown watchlist '{name}'. Available: {available}")
    return list(WATCHLISTS[name])