"""
Add VIX, India VIX and crude oil to the newest bundled snapshot, for the breach model and the implied-volatility study.

    python scripts/snapshot_macro.py

Each series is a daily close from a public file. The URLs are pinned or recorded in the manifest with a hash of
what was downloaded. prices.parquet isn't touched, so every other saved result still reproduces.
"""

import hashlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from analysis import snapshot  # noqa: E402

RAW = "https://raw.githubusercontent.com"
SOURCES = {
    "vix": {"url": f"{RAW}/datasets/finance-vix/main/data/vix-daily.csv", "date": "DATE", "value": "CLOSE",
            "from": "Cboe VIX close, via github.com/datasets/finance-vix"},
    "crude_oil": {"url": f"{RAW}/datasets/oil-prices/main/data/wti-daily.csv", "date": "Date", "value": "Price",
                  "from": "EIA WTI spot price, via github.com/datasets/oil-prices. Spot, not the CL=F future"},
    "india_vix": {"url": f"{RAW}/ODR-0777/qrd-2027-india-vix-tail-risk/main/data/yahoo_close_raw.csv", "date": "Date", "value": "^INDIAVIX",
                  "from": "Yahoo Finance ^INDIAVIX close, from a public research repository"},
}


def main() -> int:
    folder = snapshot.snapshot_dir()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    parts, notes = [], {}
    for name, source in SOURCES.items():
        response = requests.get(source["url"], timeout=60)
        response.raise_for_status()
        table = pd.read_csv(io.BytesIO(response.content), parse_dates=[source["date"]])
        series = table.set_index(source["date"])[source["value"]].dropna().sort_index().loc[manifest["start"]:manifest["end"]]
        if len(series) < 1000 or series.index.has_duplicates:
            raise ValueError(f"{name}: {len(series)} rows, duplicates: {series.index.has_duplicates}")
        parts.append(pd.DataFrame({"series": name, "date": series.index, "close": series.to_numpy(dtype=float)}))
        notes[name] = {"from": source["from"], "url": source["url"], "rows": len(series), "first": str(series.index[0].date()),
                       "last": str(series.index[-1].date()), "download_sha256": hashlib.sha256(response.content).hexdigest()}
        print(f"{name}: {len(series)} days, {notes[name]['first']} to {notes[name]['last']}")
    path = folder / "macro.parquet"
    pd.concat(parts, ignore_index=True).to_parquet(path, index=False, compression="zstd")
    manifest["files"]["macro.parquet"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["macro"] = notes
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
