"""Financial metrics with provenance and sector-aware limitations."""
from datetime import datetime, timezone
import math

METRICS = {
    "revenueGrowth": ("Revenue growth", "%", "Latest reported quarter YoY", "Sales growth measures demand; acquisitions and currency can distort it."),
    "earningsGrowth": ("Earnings growth", "%", "Latest reported quarter YoY", "Profit growth can be distorted by one-time charges and small comparison bases."),
    "profitMargins": ("Net profit margin", "%", "Trailing twelve months", "Share of revenue retained as profit; compare within the sector."),
    "operatingMargins": ("Operating margin", "%", "Trailing twelve months", "Operating profit per unit of sales before financing and tax."),
    "freeCashflow": ("Free cash flow", "currency", "Provider trailing period", "Cash after capital spending; timing and capital intensity matter."),
    "trailingEps": ("EPS", "currency/share", "Trailing twelve months", "Profit per share; dilution and exceptional items affect comparisons."),
    "trailingPE": ("P/E", "×", "Latest price / trailing earnings", "Price paid per unit of earnings; unavailable or misleading for losses."),
    "priceToBook": ("P/B", "×", "Latest price / latest book value", "Price relative to accounting equity; intangible assets limit comparisons."),
    "returnOnEquity": ("ROE", "%", "Trailing twelve months", "Profit relative to equity; leverage can inflate this measure."),
    "returnOnAssets": ("ROA", "%", "Trailing twelve months", "Profit relative to assets; asset intensity differs by industry."),
    "debtToEquity": ("Debt/equity", "%", "Latest reported balance sheet", "Debt relative to equity; banking leverage differs from industrial debt."),
    "currentRatio": ("Current ratio", "×", "Latest reported balance sheet", "Current assets relative to short-term liabilities; sector norms matter."),
    "quickRatio": ("Quick ratio", "×", "Latest reported balance sheet", "Liquid assets relative to short-term liabilities, excluding inventory."),
    "dividendYield": ("Dividend yield", "%", "Provider indicated annual / latest price", "Indicated cash yield is not assured; dividends can be cut."),
}


def metric_rows(info, sector, retrieved_at=None):
    bank = sector in {"Banking", "Financials"}
    rows = []
    for key, (label, unit, period, explanation) in METRICS.items():
        value = info.get(key)
        valid = isinstance(value, (int, float)) and math.isfinite(value)
        status = "Available" if valid else "Unavailable"
        if bank and key in {"freeCashflow", "currentRatio", "quickRatio"}:
            status, value = "Not applicable for this banking/financial grouping", None
        elif valid and unit == "%" and key not in {"debtToEquity", "dividendYield"}:
            value *= 100
        # yfinance info dividendYield is reported in percentage points; no extra ×100.
        if not valid:
            value = None
        if key == "trailingPE" and value is not None and value <= 0:
            value, status = None, "Not meaningful with non-positive earnings"
        rows.append({"metric": label, "value": value, "units": unit.replace("currency", info.get("financialCurrency") or info.get("currency") or "Unknown currency"),
                     "reporting_period": period, "source": "Yahoo Finance company snapshot",
                     "latest_reported_quarter_end": datetime.fromtimestamp(info["mostRecentQuarter"], timezone.utc).date().isoformat() if info.get("mostRecentQuarter") else "Unavailable",
                     "source_url": f"https://finance.yahoo.com/quote/{info.get('symbol', '')}/key-statistics/",
                     "retrieved_at": retrieved_at or datetime.now(timezone.utc).isoformat(), "status": status,
                     "explanation": explanation})
    return rows


def health_summary(rows, sector):
    values = {r["metric"]: r["value"] for r in rows}
    parts = []
    for metric in ("Revenue growth", "Earnings growth", "Net profit margin", "Free cash flow"):
        value = values[metric]
        if value is not None:
            parts.append(f"{metric} is {'positive' if value > 0 else 'negative' if value < 0 else 'zero'} ({value:,.2f}).")
    missing = sum(r["value"] is None for r in rows)
    parts.append(f"{missing} of {len(rows)} metrics are unavailable or inapplicable.")
    if sector in {"Banking", "Financials"}:
        parts.append("Banking requires capital adequacy, asset quality and deposit funding evidence; generic debt and liquidity ratios are insufficient.")
    elif sector in {"Technology", "IT Services"}:
        parts.append("Intangible investment and stock compensation can limit P/B and EPS comparisons for technology firms.")
    else:
        parts.append("Compare valuation and debt with same-sector peers; no universal cheap/expensive threshold is applied.")
    return " ".join(parts)


def fetch_fundamentals(symbol, sector, source="Yahoo Finance"):
    if source == "Bundled snapshot":
        from analysis import snapshot
        info = snapshot.company_info(symbol)
        retrieved_at = snapshot.manifest().get("created_at")
    else:
        import yfinance as yf

        from data_collection.provider_cache import cached
        info = dict(cached("yahoo", f"info:{symbol}", lambda: yf.Ticker(symbol).get_info()))
        retrieved_at = None
    info["symbol"] = symbol
    rows = metric_rows(info, sector, retrieved_at)
    return {"company": info.get("longName") or info.get("shortName") or symbol,
            "rows": rows, "health": health_summary(rows, sector),
            "last_fiscal_year_end": info.get("lastFiscalYearEnd"),
            "most_recent_quarter": info.get("mostRecentQuarter"),
            "period_caveat": "Latest company snapshot, retrieved now; not point-in-time financials for the historical price cutoff. Provider period labels are not audited filing dates, and the latest quarter end does not prove every metric uses that period."}
