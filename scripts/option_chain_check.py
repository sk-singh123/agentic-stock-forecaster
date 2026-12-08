"""
Compare today's option prices for one stock with this project's GARCH volatility. Needs internet access to Yahoo.

    python scripts/option_chain_check.py AAPL [--days 30] [--rate 0.04]

It takes the expiry nearest `--days` ahead and the strikes within 10% of the price, turns each bid-ask midpoint into an
implied volatility with Black-Scholes, and sets that beside GARCH's forecast for the same period. Implied is usually
higher: option sellers charge for bearing risk. Yahoo has option chains for US stocks, not Indian ones.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forecasting import registry  # noqa: E402
from pricing.black_scholes import compare_with_market  # noqa: E402


def usable_quotes(calls: pd.DataFrame, puts: pd.DataFrame, spot: float, years: float, width: float = 0.10) -> pd.DataFrame:
    """Out-of-the-money quotes with a live two-sided market. Deep or stale quotes give meaningless volatilities."""
    parts = []
    for kind, chain in (("call", calls), ("put", puts)):
        out_of_money = chain["strike"] >= spot if kind == "call" else chain["strike"] < spot
        mid = (chain["bid"] + chain["ask"]) / 2
        tight = (chain["bid"] > 0) & (chain["ask"] > chain["bid"]) & ((chain["ask"] - chain["bid"]) <= 0.25 * mid)
        keep = out_of_money & tight & ((chain["strike"] / spot - 1).abs() <= width)
        parts.append(pd.DataFrame({"strike": chain["strike"], "years": years, "mid": mid, "kind": kind})[keep])
    return pd.concat(parts, ignore_index=True).sort_values("strike", ignore_index=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("symbol")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--rate", type=float, default=0.04)
    args = parser.parse_args()
    import yfinance as yf
    ticker = yf.Ticker(args.symbol)
    history = ticker.history(period="5y", auto_adjust=True)["Close"].dropna()
    if history.empty or not ticker.options:
        raise SystemExit(f"Yahoo has no prices or no option chain for {args.symbol}.")
    today = pd.Timestamp.now().normalize()
    expiry = min(ticker.options, key=lambda e: abs((pd.Timestamp(e) - today).days - args.days))
    days = (pd.Timestamp(expiry) - today).days
    if days < 2:
        raise SystemExit("That expiry is too close; use a larger --days.")
    chain, spot = ticker.option_chain(expiry), float(history.iloc[-1])
    quotes = usable_quotes(chain.calls, chain.puts, spot, days / 365)
    if quotes.empty:
        raise SystemExit("No usable quotes. Outside US market hours Yahoo often shows bids and asks of zero; try again when it's open.")
    sessions = max(1, int(np.busday_count(today.date(), pd.Timestamp(expiry).date())))
    model = registry.create("garch").fit(history.rename("adj_close")).predict(sessions).annualized_volatility()
    dividends = ticker.dividends[ticker.dividends.index >= ticker.dividends.index.max() - pd.Timedelta(days=360)] if len(ticker.dividends) else []
    table = compare_with_market(quotes, spot, args.rate, model, float(np.sum(dividends)) / spot)
    near = table.iloc[(table["strike"] / spot - 1).abs().argsort()[:2]]["implied_volatility"].mean()
    print(table.drop(columns=["years", "model_volatility"]).round(4).to_string(index=False))
    print(f"\n{args.symbol} at {spot:.2f}, expiry {expiry} ({days} days)")
    print(f"Implied volatility at the money: {near:.1%}\nGARCH forecast for the same period: {model:.1%}\nDifference: {100 * (near - model):+.1f} points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
