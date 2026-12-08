"""
Walk-forward backtest a portfolio construction method against real
historical price data already in the database, compared honestly against
the equal_weight baseline over the identical rebalance schedule.

IMPORTANT: for --method max_sharpe, expected returns come from trailing
momentum, NOT from this project's ARIMA/CNN-LSTM/GNN-LSTM forecasting
pipeline — see portfolio/backtest.py's module docstring for exactly why
and what that does and doesn't tell you. min_variance and risk_parity
have no such caveat.

Usage:
    python scripts/run_portfolio_backtest.py --watchlist demo --method max_sharpe
    python scripts/run_portfolio_backtest.py AAPL MSFT NVDA JPM --method min_variance --rebalance-days 21
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.watchlists import DEFAULT_WATCHLIST, WATCHLISTS, resolve_watchlist
from database.queries import get_price_series
from database.session import SessionLocal
from portfolio.backtest import compare_to_equal_weight
from portfolio.currency import convert_to_usd, infer_currency, usd_fx_ticker
from portfolio.optimizer import STRATEGIES
from portfolio.significance import bootstrap_sharpe_ci, deflated_sharpe_ratio, paired_bootstrap_comparison

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _print_metrics_block(label: str, metrics: dict) -> None:
    print(f"\n  {label}")
    print(f"    Total return:            {metrics['total_return']:>+8.2%}")
    print(f"    CAGR:                    {metrics['cagr']:>+8.2%}" if metrics["cagr"] is not None else "    CAGR:                    n/a")
    print(f"    Annualized volatility:   {metrics['annualized_volatility']:>8.2%}")
    sharpe = metrics["sharpe_ratio"]
    print(f"    Sharpe ratio:            {sharpe:>8.2f}" if sharpe is not None else "    Sharpe ratio:            undefined")
    print(f"    Max drawdown:            {metrics['max_drawdown']:>+8.2%}")
    calmar = metrics["calmar_ratio"]
    print(f"    Calmar ratio:            {calmar:>8.2f}" if calmar is not None else "    Calmar ratio:            n/a")
    print(f"    Avg turnover/rebalance:  {metrics['avg_turnover_per_rebalance']:>8.2%}")
    print(f"    Total cost drag:         {metrics['total_transaction_cost_drag']:>8.2%}")
    print(f"    Rebalances:              {metrics['n_rebalances']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward backtest a portfolio strategy vs. equal_weight.")
    parser.add_argument("symbols", nargs="*")
    parser.add_argument("--watchlist", choices=sorted(WATCHLISTS))
    parser.add_argument("--method", choices=[m for m in STRATEGIES if m != "equal_weight"], default="max_sharpe")
    parser.add_argument("--rebalance-days", type=int, default=21, help="Trading days between rebalances (default: 21, ~monthly)")
    parser.add_argument("--lookback-days", type=int, default=252, help="Trading days of history used for covariance (default: 252, ~1yr)")
    parser.add_argument("--momentum-days", type=int, default=60, help="Trading days for the momentum expected-return signal (max_sharpe only)")
    parser.add_argument("--max-weight", type=float, default=1.0)
    parser.add_argument("--min-weight", type=float, default=0.0)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.0, help="One-way transaction cost in basis points (default: 10bps = 0.10%%)")
    parser.add_argument("--risk-free-rate", type=float, default=0.0)
    parser.add_argument(
        "--normalize-currency", action="store_true",
        help="Convert non-USD symbols (e.g. .NS/.BO NSE/BSE tickers) to USD via stored FX rates "
             "before backtesting — required when combining US and Indian symbols. Requires the "
             "relevant USD<CCY>=X FX rate already collected.",
    )
    parser.add_argument(
        "--no-significance", action="store_true",
        help="Skip the bootstrap significance test (faster, but 'X outperformed Y' becomes an "
             "unqualified claim about one observed path rather than a tested one).",
    )
    parser.add_argument("--n-bootstrap", type=int, default=2000, help="Bootstrap replicates for the significance test")
    args = parser.parse_args()

    if args.symbols:
        symbols = args.symbols
    elif args.watchlist:
        symbols = resolve_watchlist(args.watchlist)
    else:
        symbols = resolve_watchlist(DEFAULT_WATCHLIST)
        logger.info("No symbols or --watchlist given — defaulting to watchlist '%s': %s", DEFAULT_WATCHLIST, symbols)

    db = SessionLocal()
    try:
        currencies = {infer_currency(sym) for sym in symbols}
        if len(currencies) > 1 and not args.normalize_currency:
            logger.warning(
                "Symbols span multiple currencies (%s) but --normalize-currency was not passed — "
                "prices will be mixed as if they were the same currency. Add --normalize-currency "
                "unless you're intentionally testing the naive behavior.", sorted(currencies),
            )

        series_by_symbol = {}
        for symbol in symbols:
            s = get_price_series(db, symbol)
            if s.empty:
                logger.warning("No price history for %s — excluded from this backtest", symbol)
                continue
            if args.normalize_currency:
                currency = infer_currency(symbol)
                if currency != "USD":
                    fx_series = get_price_series(db, usd_fx_ticker(currency))
                    if fx_series.empty:
                        logger.warning(
                            "%s is priced in %s but no FX history for '%s' — excluded. Collect it: "
                            "python scripts/collect_prices.py %s --start <date> --end <date>",
                            symbol, currency, usd_fx_ticker(currency), usd_fx_ticker(currency),
                        )
                        continue
                    s = convert_to_usd(s, currency, fx_series)
            series_by_symbol[symbol] = s

        if len(series_by_symbol) < 2:
            print(f"\nOnly {len(series_by_symbol)} symbol(s) had price history — need at least 2. Run data collection first.")
            return

        # Inner join: only dates every symbol has a price for. A backtest
        # needs a fully-aligned matrix — see walk_forward_backtest's
        # explicit NaN rejection for why this isn't done implicitly there.
        prices = pd.DataFrame(series_by_symbol).dropna(how="any")
        if len(prices) < args.lookback_days + args.rebalance_days:
            print(
                f"\nOnly {len(prices)} days of ALIGNED price history across {list(prices.columns)} "
                f"(after requiring every symbol to have data on the same days) — need more than "
                f"{args.lookback_days} for --lookback-days={args.lookback_days}. Collect more history "
                f"or lower --lookback-days."
            )
            return

        try:
            comparison = compare_to_equal_weight(
                prices, method=args.method, rebalance_freq_days=args.rebalance_days,
                lookback_days=args.lookback_days, expected_return_lookback_days=args.momentum_days,
                max_weight=args.max_weight, min_weight=args.min_weight,
                transaction_cost_bps=args.transaction_cost_bps, risk_free_rate_annual=args.risk_free_rate,
            )
        except ValueError as e:
            print(f"\n{e}")
            return

        print(f"\n{'=' * 64}")
        print(f"WALK-FORWARD BACKTEST — {args.method} vs. equal_weight")
        print(f"Universe: {list(prices.columns)}")
        print(f"Period: {prices.index[0]} to {prices.index[-1]} ({len(prices)} trading days)")
        if args.method == "max_sharpe":
            print("NOTE: max_sharpe here uses a trailing-momentum expected-return proxy, NOT the")
            print("      project's ARIMA/CNN-LSTM/GNN-LSTM forecasts — see portfolio/backtest.py docstring.")
        print(f"{'=' * 64}")

        _print_metrics_block(f"{args.method} (strategy)", comparison["strategy"]["metrics"])
        _print_metrics_block("equal_weight (baseline)", comparison["baseline"]["metrics"])

        print(f"\n  {'-' * 40}")
        if comparison["outperformance_cagr"] is not None:
            verdict = "outperformed" if comparison["outperformance_cagr"] > 0 else "underperformed"
            print(f"  {args.method} {verdict} equal_weight by {comparison['outperformance_cagr']:+.2%} CAGR (one observed path)")
        if comparison["outperformance_sharpe"] is not None:
            print(f"  Sharpe difference: {comparison['outperformance_sharpe']:+.2f} (one observed path)")

        if not args.no_significance:
            strategy_returns = comparison["strategy"]["equity_curve"].pct_change().dropna()
            baseline_returns = comparison["baseline"]["equity_curve"].pct_change().dropna()
            n = min(len(strategy_returns), len(baseline_returns))
            block_size = max(5, min(20, n // 4))  # keep block_size sane for short backtests too

            if n < block_size * 2:
                print(f"\n  (Skipping significance test — only {n} return observations, too few for a reliable bootstrap.)")
            else:
                strategy_returns = strategy_returns.iloc[:n]
                baseline_returns = baseline_returns.iloc[:n]

                print(f"\n  STATISTICAL SIGNIFICANCE (block bootstrap, n={args.n_bootstrap}, block_size={block_size})")
                strategy_ci = bootstrap_sharpe_ci(strategy_returns, args.risk_free_rate, args.n_bootstrap, block_size)
                baseline_ci = bootstrap_sharpe_ci(baseline_returns, args.risk_free_rate, args.n_bootstrap, block_size)
                print(f"    {args.method} Sharpe:      {strategy_ci['point_estimate']:.2f}  (95% CI: {strategy_ci['ci_low']:.2f} to {strategy_ci['ci_high']:.2f})")
                print(f"    equal_weight Sharpe:  {baseline_ci['point_estimate']:.2f}  (95% CI: {baseline_ci['ci_low']:.2f} to {baseline_ci['ci_high']:.2f})")

                paired = paired_bootstrap_comparison(
                    strategy_returns, baseline_returns, metric="sharpe",
                    risk_free_rate_annual=args.risk_free_rate, n_bootstrap=args.n_bootstrap, block_size=block_size,
                )
                print(f"\n    Sharpe difference ({args.method} - equal_weight): {paired['point_diff']:+.2f}")
                print(f"    95% CI on the difference: {paired['ci_low']:+.2f} to {paired['ci_high']:+.2f}")
                print(f"    P(this method's Sharpe > equal_weight's, given this data): {paired['prob_a_better']:.0%}")
                if paired["significant"]:
                    print("    -> STATISTICALLY SIGNIFICANT at 95% confidence: the CI excludes zero.")
                else:
                    print("    -> NOT statistically significant: the CI includes zero — the observed difference")
                    print("       could plausibly be noise given this amount of data, not necessarily a real edge.")

                if len(strategy_returns) >= 10:
                    # n_trials = the number of allocation STRATEGIES this project actually
                    # implements (portfolio/optimizer.py's STRATEGIES) — if you ran all of
                    # them and picked whichever looked best, that's exactly the selection
                    # process the Deflated Sharpe Ratio corrects for. Using this real count
                    # rather than n_trials=1 is the honest choice here, not the flattering one.
                    try:
                        dsr = deflated_sharpe_ratio(strategy_returns, n_trials=len(STRATEGIES), risk_free_rate_annual=args.risk_free_rate)
                        print(f"\n  DEFLATED SHARPE RATIO (correcting for having tested {len(STRATEGIES)} strategies)")
                        print(f"    P(true Sharpe > 0 | selected as best among {len(STRATEGIES)} strategies): {dsr['deflated_sharpe_ratio']:.1%}")
                        if dsr["deflated_sharpe_ratio"] < 0.95:
                            print("    -> Below the conventional 95% confidence threshold — this could be the best of")
                            print(f"       {len(STRATEGIES)} strategies by chance, not necessarily genuine skill.")
                    except ValueError as e:
                        print(f"\n  (Skipping Deflated Sharpe Ratio: {e})")
        print(f"{'=' * 64}\n")
    finally:
        db.close()


if __name__ == "__main__":
    main()