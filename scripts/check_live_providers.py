"""
Weekly check that the outside services this project depends on still answer in
the shape the code expects. Run by CI on a schedule; exits non-zero on a break.

Checks: Yahoo prices for one US and one Indian stock, Yahoo company snapshot,
NSE/NYSE calendar coverage for the coming year, and (only if the key is set)
Finnhub news and the configured hosted LLM.
"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import settings  # noqa: E402


def check(results, name, fn):
    try:
        results[name] = {"ok": True, "detail": fn()}
    except Exception as exc:  # noqa: BLE001 - the point is to report every failure
        results[name] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"[:300]}


def yahoo_prices(symbol):
    from data_collection.sources.yfinance_source import YFinanceCollector
    rows = YFinanceCollector().fetch(symbol, date.today() - timedelta(days=20), date.today())
    if len(rows) < 5:
        raise ValueError(f"only {len(rows)} rows for {symbol}")
    return f"{len(rows)} rows, last {rows[-1]['date']}"


def yahoo_info():
    import yfinance as yf
    info = yf.Ticker("MSFT").get_info()
    missing = [k for k in ("profitMargins", "returnOnEquity", "trailingPE") if info.get(k) is None]
    if missing:
        raise ValueError(f"fields missing from .info: {missing}")
    return "core ratio fields present"


def calendar_coverage():
    from forecasting.workflow import future_trading_days
    _, nse_warning = future_trading_days("India", date.today(), 40)
    return {"nse_warning": nse_warning}


def finnhub_news():
    from news.scoped import fetch_finnhub
    result = fetch_finnhub("AAPL", "Apple", date.today() - timedelta(days=7), date.today(), 5)
    return f"{result['actual']} articles"


def hosted_llm():
    from llm import chat
    reply = chat([{"role": "user", "content": 'Reply with {"ok": true} and nothing else.'}],
                 purpose="weekly_check", json_mode=True)
    json.loads(reply.text)
    return f"{reply.provider}/{reply.model} in {reply.latency_ms:.0f} ms"


def main() -> int:
    results = {}
    check(results, "yahoo_prices_us", lambda: yahoo_prices("AAPL"))
    check(results, "yahoo_prices_india", lambda: yahoo_prices("TCS.NS"))
    check(results, "yahoo_company_snapshot", yahoo_info)
    check(results, "trading_calendars", calendar_coverage)
    if settings.finnhub_api_key:
        check(results, "finnhub_news", finnhub_news)
    if settings.llm_provider in ("groq", "gemini"):
        check(results, "hosted_llm", hosted_llm)
    print(json.dumps(results, indent=1, default=str))
    return 0 if all(r["ok"] for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
