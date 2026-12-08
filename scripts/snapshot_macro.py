"""
Add the breach model's macro series (VIX, India VIX, crude oil, USD/INR) to the newest bundled snapshot.

Run once, on a machine that can reach Yahoo:
    python scripts/snapshot_macro.py

Prices already in the snapshot are left exactly as they are, so every other saved result still reproduces.
Then re-run `make var-study` to see whether the extra features help.
"""

import hashlib
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from analysis import snapshot  # noqa: E402
from data_collection.sources.yfinance_source import YFinanceCollector  # noqa: E402
from risk.features import MACRO_SERIES  # noqa: E402


def main() -> int:
    folder = snapshot.snapshot_dir()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    path = folder / "prices.parquet"
    prices = pd.read_parquet(path)
    start, end = date.fromisoformat(manifest["start"]), date.fromisoformat(manifest["end"])
    collector, added, failed = YFinanceCollector(), [], {}
    for ticker in MACRO_SERIES.values():
        if ticker in set(prices["symbol"]):
            continue
        try:
            rows = pd.DataFrame(collector.fetch(ticker, start, end))
            if rows.empty:
                raise ValueError("no rows returned")
            rows["date"] = pd.to_datetime(rows["date"])
            prices = pd.concat([prices, rows[prices.columns]], ignore_index=True)
            manifest["price_rows"][ticker] = len(rows)
            added.append(f"{ticker}: {len(rows)} days from {rows['date'].min().date()}")
        except Exception as exc:  # noqa: BLE001
            failed[ticker] = f"{type(exc).__name__}: {exc}"[:200]
    if added:
        prices.sort_values(["symbol", "date"]).reset_index(drop=True).to_parquet(path, index=False, compression="zstd")
        manifest["files"]["prices.parquet"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("\n".join(added) or "nothing added")
    print("\n".join(f"FAILED {t}: {e}" for t, e in failed.items()))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
