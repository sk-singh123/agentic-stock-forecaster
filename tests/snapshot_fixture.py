"""Writes a small synthetic snapshot in the same layout scripts/snapshot_market_data.py produces.

Prices are seeded geometric random walks, labelled synthetic in the manifest.
Used only by tests and the local Docker smoke run.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SECTOR_DRIFT = {"Technology": 0.0006, "Financials": 0.0003, "Energy": 0.0001, "IT Services": 0.0004,
                "Banking": 0.0003, "Benchmark": 0.0003}


def write_snapshot(folder: Path, symbols: dict[str, str], start="2019-01-01", end="2026-12-04", seed=7) -> Path:
    """symbols maps ticker -> sector. Returns the snapshot folder."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    market = rng.normal(0, 0.009, len(dates))
    rows = []
    for symbol, sector in symbols.items():
        returns = SECTOR_DRIFT.get(sector, 0.0003) + 0.8 * market + rng.normal(0, 0.012, len(dates))
        close = 100 * np.exp(np.cumsum(returns))
        rows.append(pd.DataFrame({"symbol": symbol, "date": dates, "open": close * 0.998, "high": close * 1.01,
                                  "low": close * 0.99, "close": close, "adj_close": close,
                                  "volume": rng.integers(1_000_000, 5_000_000, len(dates))}))
    pd.concat(rows).to_parquet(folder / "prices.parquet", index=False)
    fundamentals = {s: {"symbol": s, "longName": f"{s} Synthetic Ltd", "currency": "USD", "profitMargins": 0.21,
                        "returnOnEquity": 0.18, "trailingPE": 24.5, "debtToEquity": 55.0, "revenueGrowth": 0.07}
                    for s in symbols}
    news = {s: [{"headline": f"{s} Synthetic Ltd reports quarterly results", "summary": "Revenue rose 7% year on year.",
                 "url": f"https://example.com/{s.lower()}-results", "publisher": "Example Wire",
                 "published_at": "2026-11-20T10:00:00+00:00"}] for s in symbols}
    (folder / "fundamentals.json").write_text(json.dumps(fundamentals))
    (folder / "news.json").write_text(json.dumps(news))
    (folder / "manifest.json").write_text(json.dumps({"start": start, "end": end, "synthetic": True,
                                                      "price_rows": {s: len(dates) for s in symbols}, "failures": {}}))
    return folder
