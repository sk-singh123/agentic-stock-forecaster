"""Price panels from the frozen snapshot, so every research number reproduces from the same file."""

from __future__ import annotations

import pandas as pd

from analysis import snapshot
from config.market_universe import MARKET_UNIVERSE

BENCHMARK = {"US": "^GSPC", "India": "^NSEI"}


def sector_of() -> dict[str, str]:
    return {s: sector for country in MARKET_UNIVERSE.values() for sector, symbols in country.items()
            for s in symbols}


def country_of(symbol: str) -> str:
    return "India" if symbol.endswith((".NS", ".BO")) else "US"


def adjusted_closes(symbols, start=None, end=None) -> pd.DataFrame:
    frames = {}
    for s in symbols:
        try:
            frames[s] = snapshot.price_frame(s, start, end)["adj_close"]
        except KeyError:
            continue
    return pd.DataFrame(frames).sort_index()


def study_universe(per_country: int = 12) -> list[str]:
    """Deterministic, sector-balanced pick: walk the curated sectors round-robin, first listed stock first."""
    available = set(snapshot.load()["prices"])
    chosen = []
    for country, sectors in MARKET_UNIVERSE.items():
        queues = {sector: [s for s in symbols if s in available] for sector, symbols in sectors.items()}
        picked, depth = [], 0
        while len(picked) < per_country and any(len(q) > depth for q in queues.values()):
            for queue in queues.values():
                if len(queue) > depth and len(picked) < per_country:
                    picked.append(queue[depth])
            depth += 1
        chosen += picked
    return chosen
