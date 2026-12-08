"""
Construct a portfolio allocation from stored forecasts + historical
covariance, print it, and store it.

Requires forecasting to have already been run for these symbols
(scripts/run_forecasting.py or scripts/run_agent.py) — this script
reads existing PriceForecast rows, it doesn't compute new forecasts.

Usage:
    python scripts/run_portfolio.py AAPL MSFT NVDA --method max_sharpe
    python scripts/run_portfolio.py --watchlist demo --method risk_parity --max-weight 0.4
    python scripts/run_portfolio.py --watchlist demo --method min_variance
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.watchlists import DEFAULT_WATCHLIST, WATCHLISTS, resolve_watchlist
from database.session import SessionLocal
from portfolio.engine import InsufficientDataError, PortfolioEngine
from portfolio.optimizer import STRATEGIES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Construct a portfolio allocation from stored data.")
    parser.add_argument(
        "symbols", nargs="*",
        help="Ticker symbols. Omit and use --watchlist instead for a predefined universe.",
    )
    parser.add_argument("--watchlist", choices=sorted(WATCHLISTS))
    parser.add_argument("--method", choices=sorted(STRATEGIES), default="max_sharpe")
    parser.add_argument(
        "--forecast-model", default="arima", choices=["arima", "cnn_lstm", "gnn_lstm", "naive", "momentum"],
        help="Where expected returns come from: a stored return forecast, or momentum (default: arima)",
    )
    parser.add_argument("--max-weight", type=float, default=1.0, help="Cap on any single position (0-1)")
    parser.add_argument("--min-weight", type=float, default=0.0)
    parser.add_argument("--risk-free-rate", type=float, default=0.0, help="Annualized, e.g. 0.04 for 4%%")
    parser.add_argument("--correlation-window", type=int, default=90)
    parser.add_argument("--no-store", action="store_true", help="Print only, don't write to the database")
    parser.add_argument(
        "--normalize-currency", action="store_true",
        help="Convert non-USD symbols (e.g. .NS/.BO NSE/BSE tickers) to USD via stored FX rates "
             "before computing covariance — required when combining US and Indian symbols. "
             "See portfolio/currency.py. Requires the relevant USD<CCY>=X FX rate already collected "
             "(e.g. python scripts/collect_prices.py USDINR=X --start ... --end ...).",
    )
    args = parser.parse_args()

    if args.symbols:
        symbols = args.symbols
    elif args.watchlist:
        symbols = resolve_watchlist(args.watchlist)
    else:
        symbols = resolve_watchlist(DEFAULT_WATCHLIST)
        logger.info("No symbols or --watchlist given — defaulting to watchlist '%s': %s", DEFAULT_WATCHLIST, symbols)

    from portfolio.currency import infer_currency
    currencies = {infer_currency(s) for s in symbols}
    if len(currencies) > 1 and not args.normalize_currency:
        logger.warning(
            "Symbols span multiple currencies (%s) but --normalize-currency was not passed — "
            "covariance will silently mix local-currency returns as if they were the same unit. "
            "Add --normalize-currency unless you're intentionally testing the naive behavior.",
            sorted(currencies),
        )

    db = SessionLocal()
    try:
        engine = PortfolioEngine(
            db, risk_free_rate_annual=args.risk_free_rate, correlation_window_days=args.correlation_window,
            normalize_currency=args.normalize_currency,
        )
        try:
            if args.no_store:
                result = engine.construct(
                    symbols, method=args.method, forecast_model=args.forecast_model,
                    max_weight=args.max_weight, min_weight=args.min_weight,
                )
            else:
                result = engine.compute_and_store(
                    symbols, method=args.method, forecast_model=args.forecast_model,
                    max_weight=args.max_weight, min_weight=args.min_weight,
                )
        except InsufficientDataError as e:
            print(f"\nCannot construct a portfolio: {e}")
            print("Run scripts/run_forecasting.py (or run_agent.py) for these symbols first.")
            return
        except ValueError as e:
            # Covers infeasible weight-bound combinations from the optimizer
            # (e.g. --max-weight too low for the number of usable symbols) and
            # an unrecognized --method — both are user-input errors with a
            # clear cause already in the message, not a bug to trace through.
            print(f"\n{e}")
            return

        print(f"\n{'=' * 60}")
        print(f"PORTFOLIO — method={result['method']}, forecast_model={result['forecast_model']}")
        print(f"{'=' * 60}")
        for symbol, weight in result["weights"].sort_values(ascending=False).items():
            annual_return = result["expected_returns"][symbol]
            print(f"  {symbol:<8} {weight:>7.2%}   (expected annual return: {annual_return:>+7.2%})")
        if result["excluded_symbols"]:
            print(f"\nExcluded (missing forecast or price history): {result['excluded_symbols']}")
        print(f"\nPortfolio expected return (annualized): {result['portfolio_expected_return']:>+.2%}")
        print(f"Portfolio volatility (annualized):      {result['portfolio_volatility']:>.2%}")
        sharpe = result["portfolio_sharpe"]
        print(f"Portfolio Sharpe ratio:                 {sharpe:.2f}" if sharpe is not None else "Portfolio Sharpe ratio:                 undefined (zero volatility)")
        print(f"Weight concentration (HHI):             {result['weight_concentration_hhi']:.3f}  (1/N={1 / len(result['weights']):.3f} = fully diversified)")
        if not args.no_store:
            print(f"\nStored {result['n_stored']} allocation(s) as of {result['as_of_date']}.")
        print(f"{'=' * 60}\n")
    finally:
        db.close()


if __name__ == "__main__":
    main()