"""
Freeze a market-data snapshot so the demo, the forecast study and the backtests
run offline and give the same numbers every time.

It downloads daily prices for every curated US and India candidate, plus the
benchmarks and the USD/INR rate, then company snapshots (yfinance .info) and
recent Yahoo headlines. Everything is written to data/snapshots/<end-date>/
with a manifest of row counts, failures and file hashes.

Run it once from the repository root, on a machine that can reach Yahoo:
    python scripts/snapshot_market_data.py
    python scripts/snapshot_market_data.py --start 2018-01-01 --end 2026-12-04

Takes about 3-6 minutes. Re-running with the same dates overwrites that folder.
"""

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from config.market_universe import MARKET_METADATA, all_candidates  # noqa: E402
from data_collection.sources.yfinance_source import YFinanceCollector  # noqa: E402

BENCHMARKS = ["SPY", "^GSPC", "^NSEI", "USDINR=X"]
INFO_KEYS = ["symbol", "longName", "shortName", "sector", "industry", "currency", "financialCurrency",
             "mostRecentQuarter", "lastFiscalYearEnd", "revenueGrowth", "earningsGrowth", "profitMargins",
             "operatingMargins", "freeCashflow", "trailingEps", "trailingPE", "priceToBook", "returnOnEquity",
             "returnOnAssets", "debtToEquity", "currentRatio", "quickRatio", "dividendYield", "marketCap", "beta"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=str(date.today() - timedelta(days=1)), help="last completed trading day")
    parser.add_argument("--news-days", type=int, default=30)
    parser.add_argument("--pause", type=float, default=0.4, help="seconds between Yahoo requests")
    args = parser.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)

    candidates = [s for country in MARKET_METADATA for s in all_candidates(country)]
    symbols = list(dict.fromkeys([*candidates, *BENCHMARKS]))
    out = Path("data/snapshots") / end.isoformat()
    out.mkdir(parents=True, exist_ok=True)
    print(f"Snapshot {start} to {end}: {len(symbols)} symbols -> {out}")

    collector = YFinanceCollector()
    frames, failures = [], {}
    for i, symbol in enumerate(symbols, 1):
        try:
            rows = collector.fetch(symbol, start, end)
            if not rows:
                raise ValueError("no rows returned")
            frames.append(pd.DataFrame(rows))
            print(f"  [{i}/{len(symbols)}] {symbol}: {len(rows)} days")
        except Exception as exc:  # noqa: BLE001 - one delisted ticker shouldn't stop the snapshot
            failures[symbol] = f"prices: {type(exc).__name__}: {exc}"[:300]
            print(f"  [{i}/{len(symbols)}] {symbol}: FAILED ({failures[symbol]})")
        time.sleep(args.pause)
    prices = pd.concat(frames, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.sort_values(["symbol", "date"]).reset_index(drop=True)
    try:
        prices_path = out / "prices.parquet"
        prices.to_parquet(prices_path, index=False, compression="zstd")
    except ImportError:
        prices_path = out / "prices.csv.gz"
        prices.to_csv(prices_path, index=False, compression="gzip")

    import yfinance as yf

    from news.scoped import fetch_yahoo

    fundamentals, news = {}, {}
    news_start = end - timedelta(days=args.news_days)
    for i, symbol in enumerate(candidates, 1):
        try:
            info = yf.Ticker(symbol).get_info()
            fundamentals[symbol] = {k: info.get(k) for k in INFO_KEYS if info.get(k) is not None}
            fundamentals[symbol]["symbol"] = symbol
        except Exception as exc:  # noqa: BLE001
            failures[f"{symbol} info"] = f"{type(exc).__name__}: {exc}"[:300]
        company = fundamentals.get(symbol, {}).get("longName", symbol)
        try:
            result = fetch_yahoo(symbol, company, news_start, end + timedelta(days=1), 25)
            news[symbol] = [{k: a.get(k) for k in ("headline", "summary", "url", "publisher", "published_at")}
                            for a in result["articles"]]
        except Exception as exc:  # noqa: BLE001
            failures[f"{symbol} news"] = f"{type(exc).__name__}: {exc}"[:300]
        print(f"  [{i}/{len(candidates)}] {symbol}: info {'ok' if symbol in fundamentals else 'missing'}, "
              f"{len(news.get(symbol, []))} headlines")
        time.sleep(args.pause)
    (out / "fundamentals.json").write_text(json.dumps(fundamentals, indent=1, default=str), encoding="utf-8")
    (out / "news.json").write_text(json.dumps(news, indent=1, default=str), encoding="utf-8")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "start": str(start), "end": str(end),
        "python": platform.python_version(), "yfinance": yf.__version__, "pandas": pd.__version__,
        "countries": {c: MARKET_METADATA[c]["benchmark"] for c in MARKET_METADATA},
        "symbols_requested": len(symbols),
        "price_rows": {s: int(n) for s, n in prices.groupby("symbol").size().items()},
        "fundamentals": len(fundamentals), "headlines": sum(len(v) for v in news.values()),
        "failures": failures,
        "files": {p.name: sha256(p) for p in (prices_path, out / "fundamentals.json", out / "news.json")},
        "caveat": "Today's curated list applied to past prices, so delisted or demoted stocks are missing "
                  "(survivorship bias). Company snapshots are current values, not point-in-time.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"\nDone: {len(manifest['price_rows'])} symbols with prices, {manifest['fundamentals']} company snapshots, "
          f"{manifest['headlines']} headlines, {len(failures)} failures. Folder: {out}")


if __name__ == "__main__":
    main()
