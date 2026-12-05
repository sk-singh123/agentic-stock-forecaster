"""
Collector for SEC EDGAR's `companyfacts` API — the authoritative, free
source for as-filed financial data (10-K/10-Q), tagged with standardized
XBRL concepts (e.g. `NetIncomeLoss`, `Assets`).

SEC requires a descriptive User-Agent header identifying the requester
(no API key, but this header is mandatory — see settings.sec_edgar_user_agent).
Docs: https://www.sec.gov/os/webmaster-faq#developers
"""

from datetime import datetime
from typing import Any

import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings
from data_collection.sources.financials_base import BaseFinancialsCollector

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# canonical_name -> (us-gaap XBRL tag, statement_type)
XBRL_TAG_MAP: dict[str, tuple[str, str]] = {
    "total_revenue": ("Revenues", "income_statement"),
    "gross_profit": ("GrossProfit", "income_statement"),
    "operating_income": ("OperatingIncomeLoss", "income_statement"),
    "net_income": ("NetIncomeLoss", "income_statement"),
    "total_assets": ("Assets", "balance_sheet"),
    "total_liabilities": ("Liabilities", "balance_sheet"),
    "total_equity": ("StockholdersEquity", "balance_sheet"),
    "current_assets": ("AssetsCurrent", "balance_sheet"),
    "current_liabilities": ("LiabilitiesCurrent", "balance_sheet"),
    "cash_and_equivalents": ("CashAndCashEquivalentsAtCarryingValue", "balance_sheet"),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities", "cash_flow"),
    "capital_expenditures": ("PaymentsToAcquirePropertyPlantAndEquipment", "cash_flow"),
    "shares_outstanding": ("CommonStockSharesOutstanding", "balance_sheet"),
}

FORM_TO_PERIOD_TYPE = {"10-K": "annual", "10-Q": "quarterly"}


class SECEdgarCollector(BaseFinancialsCollector):
    source_name = "sec_edgar"

    # Class-level cache: the ticker->CIK map is ~10MB and doesn't change
    # within a run, so fetch it once no matter how many symbols we process.
    _ticker_to_cik_cache: dict[str, int] | None = None

    def __init__(self) -> None:
        self._headers = {"User-Agent": settings.sec_edgar_user_agent}

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def _get_cik(self, symbol: str) -> int:
        if SECEdgarCollector._ticker_to_cik_cache is None:
            resp = requests.get(TICKER_MAP_URL, headers=self._headers, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            SECEdgarCollector._ticker_to_cik_cache = {
                row["ticker"].upper(): row["cik_str"] for row in data.values()
            }
        cik = SECEdgarCollector._ticker_to_cik_cache.get(symbol.upper())
        if cik is None:
            raise ValueError(f"No CIK found for symbol '{symbol}' in SEC's ticker map")
        return cik

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def _download(self, cik: int) -> dict[str, Any]:
        url = COMPANY_FACTS_URL.format(cik=cik)
        resp = requests.get(url, headers=self._headers, timeout=15)
        resp.raise_for_status()
        return resp.json()

    def fetch(self, symbol: str) -> list[dict[str, Any]]:
        cik = self._get_cik(symbol)
        raw = self._download(cik)
        return self._transform(raw, symbol)

    @staticmethod
    def _transform(raw: dict[str, Any], symbol: str) -> list[dict[str, Any]]:
        """Pure function: SEC companyfacts JSON -> canonical EAV rows. No network calls."""
        rows: list[dict[str, Any]] = []
        gaap_facts = raw.get("facts", {}).get("us-gaap", {})

        for canonical_name, (tag, statement_type) in XBRL_TAG_MAP.items():
            tag_data = gaap_facts.get(tag)
            if not tag_data:
                continue
            usd_values = tag_data.get("units", {}).get("USD", [])
            # USD unit is wrong for share counts, but SEC still nests some under USD/shares
            share_values = tag_data.get("units", {}).get("shares", [])
            entries = usd_values if canonical_name != "shares_outstanding" else share_values

            for entry in entries:
                form = entry.get("form")
                period_type = FORM_TO_PERIOD_TYPE.get(form)
                if period_type is None:
                    continue  # skip amendments (10-K/A) and other filing types for now
                if "end" not in entry or "val" not in entry:
                    continue

                rows.append(
                    {
                        "symbol": symbol,
                        "statement_type": statement_type,
                        "period_end": datetime.strptime(entry["end"], "%Y-%m-%d").date(),
                        "period_type": period_type,
                        "line_item": canonical_name,
                        "value": float(entry["val"]),
                        "filed_date": (
                            datetime.strptime(entry["filed"], "%Y-%m-%d").date()
                            if "filed" in entry
                            else None
                        ),
                    }
                )
        return rows
