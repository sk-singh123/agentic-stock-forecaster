"""Read the frozen market-data snapshot made by scripts/snapshot_market_data.py.

The demo and the research scripts use it so they run offline and reproduce.
DATA_SNAPSHOT_DIR picks a folder; left empty, the newest folder under
data/snapshots/ that has a manifest.json is used.
"""

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from config.settings import settings

ROOT = Path(__file__).resolve().parents[1]
SOURCE_LABEL = "Bundled snapshot"


class SnapshotMissing(FileNotFoundError):
    pass


def snapshot_dir() -> Path:
    if settings.data_snapshot_dir:
        path = Path(settings.data_snapshot_dir)
        path = path if path.is_absolute() else ROOT / path
        if not (path / "manifest.json").exists():
            raise SnapshotMissing(f"No manifest.json in DATA_SNAPSHOT_DIR={settings.data_snapshot_dir}.")
        return path
    folders = sorted(p.parent for p in (ROOT / "data/snapshots").glob("*/manifest.json"))
    if not folders:
        raise SnapshotMissing("No data snapshot found under data/snapshots/. Run scripts/snapshot_market_data.py "
                              "on a machine with internet access, or choose Yahoo Finance as the source.")
    return folders[-1]


@lru_cache(maxsize=4)
def _load(folder: str) -> dict:
    path = Path(folder)
    parquet, csv = path / "prices.parquet", path / "prices.csv.gz"
    prices = pd.read_parquet(parquet) if parquet.exists() else pd.read_csv(csv, parse_dates=["date"])
    prices["date"] = pd.to_datetime(prices["date"])
    read = lambda name: json.loads((path / name).read_text(encoding="utf-8")) if (path / name).exists() else {}  # noqa: E731
    return {"prices": {s: g.drop(columns="symbol").set_index("date").sort_index()
                       for s, g in prices.groupby("symbol")},
            "fundamentals": read("fundamentals.json"), "news": read("news.json"), "manifest": read("manifest.json")}


def load() -> dict:
    return _load(str(snapshot_dir()))


def manifest() -> dict:
    return load()["manifest"]


def end_date() -> pd.Timestamp:
    return pd.Timestamp(manifest()["end"])


def price_frame(symbol: str, start=None, end=None) -> pd.DataFrame:
    frames = load()["prices"]
    if symbol not in frames:
        raise KeyError(f"{symbol} is not in the bundled snapshot")
    frame = frames[symbol]
    return frame.loc[str(start) if start else None:str(end) if end else None].copy()


def company_info(symbol: str) -> dict:
    info = load()["fundamentals"].get(symbol)
    if not info:
        raise KeyError(f"No company snapshot for {symbol}")
    return dict(info)


def headlines(symbol: str) -> list[dict]:
    return list(load()["news"].get(symbol, []))
