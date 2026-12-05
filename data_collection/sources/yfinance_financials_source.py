"""
Collector for financial statements via yfinance's Ticker.income_stmt /
balance_sheet / cashflow (and their quarterly_* counterparts).

yfinance's row labels have shifted across versions (e.g. "Total Debt" vs
"TotalDebt"), so each canonical field maps to a list of label ALIASES —
we take the first one present in the DataFrame's index.
"""

from datetime import date
from typing import Any

import pandas as pd
import yfinance as yf
from tenacity import retry, stop_after_attempt, wait_exponential

from data_collection.sources.financials_base import BaseFinancialsCollector

# canonical_name -> ordered list of yfinance row-label variants to try
LABEL_ALIASES: dict[str, list[str]] = {
    "total_revenue": ["Total Revenue", "TotalRevenue"],
    "gross_profit": ["Gross Profit", "GrossProfit"],
    "operating_income": ["Operating Income", "OperatingIncome"],
    "net_income": ["Net Income", "NetIncome", "Net Income Common Stockholders"],
    "total_assets": ["Total Assets", "TotalAssets"],
    "total_liabilities": [
        "Total Liabilities Net Minority Interest",
        "Total Liab",
        "TotalLiabilitiesNetMinorityInterest",
    ],
    "total_equity": [
        "Total Equity Gross Minority Interest",
        "Stockholders Equity",
        "Total Stockholder Equity",
    ],
    "current_assets": ["Current Assets", "CurrentAssets"],
    "current_liabilities": ["Current Liabilities", "CurrentLiabilities"],
    "cash_and_equivalents": [
        "Cash And Cash Equivalents",
        "Cash Cash Equivalents And Short Term Investments",
    ],
    "total_debt": ["Total Debt", "TotalDebt"],
    "operating_cash_flow": ["Operating Cash Flow", "Total Cash From Operating Activities"],
    "capital_expenditures": ["Capital Expenditure", "Capital Expenditures"],
    "shares_outstanding": ["Share Issued", "Ordinary Shares Number"],
}

# Which yfinance statement each canonical field lives in
FIELD_STATEMENT: dict[str, str] = {
    "total_revenue": "income_statement",
    "gross_profit": "income_statement",
    "operating_income": "income_statement",
    "net_income": "income_statement",
    "total_assets": "balance_sheet",
    "total_liabilities": "balance_sheet",
    "total_equity": "balance_sheet",
    "current_assets": "balance_sheet",
    "current_liabilities": "balance_sheet",
    "cash_and_equivalents": "balance_sheet",
    "total_debt": "balance_sheet",
    "shares_outstanding": "balance_sheet",
    "operating_cash_flow": "cash_flow",
    "capital_expenditures": "cash_flow",
}


class YFinanceFinancialsCollector(BaseFinancialsCollector):
    source_name = "yfinance"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def _download(self, symbol: str) -> dict[str, pd.DataFrame]:
        """Network calls, isolated so retries don't touch transform logic."""
        ticker = yf.Ticker(symbol)
        return {
            "income_statement_annual": ticker.income_stmt,
            "income_statement_quarterly": ticker.quarterly_income_stmt,
            "balance_sheet_annual": ticker.balance_sheet,
            "balance_sheet_quarterly": ticker.quarterly_balance_sheet,
            "cash_flow_annual": ticker.cashflow,
            "cash_flow_quarterly": ticker.quarterly_cashflow,
        }

    def fetch(self, symbol: str) -> list[dict[str, Any]]:
        frames = self._download(symbol)
        return self._transform(frames, symbol)

    @staticmethod
    def _transform(frames: dict[str, pd.DataFrame], symbol: str) -> list[dict[str, Any]]:
        """Pure function: yfinance DataFrames -> canonical EAV rows. No network calls."""
        rows: list[dict[str, Any]] = []

        for frame_key, df in frames.items():
            if df is None or df.empty:
                continue
            statement_type = "_".join(frame_key.split("_")[:-1])  # e.g. "income_statement"
            period_type = "quarterly" if frame_key.endswith("quarterly") else "annual"

            for canonical_name, aliases in LABEL_ALIASES.items():
                if FIELD_STATEMENT[canonical_name] != statement_type:
                    continue
                label = next((a for a in aliases if a in df.index), None)
                if label is None:
                    continue

                for period_end_ts, value in df.loc[label].items():
                    if pd.isna(value):
                        continue
                    period_end: date = period_end_ts.date()
                    rows.append(
                        {
                            "symbol": symbol,
                            "statement_type": statement_type,
                            "period_end": period_end,
                            "period_type": period_type,
                            "line_item": canonical_name,
                            "value": float(value),
                        }
                    )
        return rows
