"""Bounded data collection and explicit provider failures."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import pandas as pd
from analysis import snapshot
from data_collection.sources.yfinance_source import YFinanceCollector


def load_prices(symbols, start, end, source="Yahoo Finance"):
    """Daily OHLCV per symbol from Yahoo, PostgreSQL or the bundled snapshot.

    If Yahoo fails for a symbol (rate limits are common on shared hosts) and the
    snapshot has it, the snapshot is used and the switch is reported in `errors`.
    """
    frames, errors = {}, {}
    def fetch(symbol):
        if source == snapshot.SOURCE_LABEL:
            return snapshot.price_frame(symbol, start, end)
        if source == "PostgreSQL":
            from database.session import SessionLocal
            from database.queries import get_reconciled_price_rows
            with SessionLocal() as db:
                rows = get_reconciled_price_rows(db, symbol)
                frame = pd.DataFrame([{**{k: getattr(r, k) for k in ("open", "high", "low", "close", "adj_close", "volume")}, "date": d} for d, r in rows.items()])
                if frame.empty:
                    raise ValueError("No database history")
                frame = frame.set_index("date").sort_index()
            frame.index = pd.to_datetime(frame.index)
            return frame.loc[str(start):str(end)]
        rows = YFinanceCollector().fetch(symbol, start, end)
        if not rows:
            raise ValueError("Provider returned no history")
        frame = pd.DataFrame(rows).set_index("date")
        frame.index = pd.to_datetime(frame.index)
        return frame.sort_index()
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {pool.submit(fetch, s): s for s in dict.fromkeys(symbols)}
        for task in as_completed(tasks):
            symbol = tasks[task]
            try:
                frame = task.result()
                if frame.empty:
                    raise ValueError("No price rows")
                frames[symbol] = frame
            except Exception as exc:
                errors[symbol] = f"History unavailable ({type(exc).__name__})"
                if source == "Yahoo Finance":
                    _fall_back_to_snapshot(symbol, start, end, frames, errors, exc)
    return frames, errors


def _fall_back_to_snapshot(symbol, start, end, frames, errors, exc):
    try:
        frame = snapshot.price_frame(symbol, start, end)
    except (snapshot.SnapshotMissing, KeyError):
        return
    if not frame.empty:
        frames[symbol] = frame
        errors[symbol] = (f"Yahoo failed ({type(exc).__name__}); used the bundled snapshot through "
                          f"{frame.index[-1].date()} instead.")


def collect_candidates(symbols, source, as_of=None):
    end = as_of or date.today()-timedelta(days=1)
    return load_prices(symbols, end-timedelta(days=6*366), end, source)
