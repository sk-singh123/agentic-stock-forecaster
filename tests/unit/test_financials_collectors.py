"""
Tests financial collector logic WITHOUT hitting yfinance or SEC EDGAR's
real APIs — same philosophy as tests/unit/test_collectors.py in Phase 4:
pure `_transform()` functions get fabricated, API-shaped input directly.
"""

from datetime import date

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from data_collection.sources.financials_base import BaseFinancialsCollector
from data_collection.sources.sec_edgar_source import SECEdgarCollector
from data_collection.sources.yfinance_financials_source import YFinanceFinancialsCollector
from database.models.financial_statement import FinancialLineItem
from database.session import Base


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


# --- yfinance transform ---


def test_yfinance_transform_maps_known_labels_to_canonical_names():
    income_df = pd.DataFrame(
        {pd.Timestamp("2025-09-30"): [391_035_000_000.0, 93_736_000_000.0]},
        index=["Total Revenue", "Net Income"],
    )
    balance_df = pd.DataFrame(
        {pd.Timestamp("2025-09-30"): [364_980_000_000.0, 308_030_000_000.0]},
        index=["Total Assets", "Total Liab"],
    )
    frames = {
        "income_statement_annual": income_df,
        "income_statement_quarterly": pd.DataFrame(),
        "balance_sheet_annual": balance_df,
        "balance_sheet_quarterly": pd.DataFrame(),
        "cash_flow_annual": pd.DataFrame(),
        "cash_flow_quarterly": pd.DataFrame(),
    }

    rows = YFinanceFinancialsCollector._transform(frames, "AAPL")
    by_item = {r["line_item"]: r for r in rows}

    assert by_item["total_revenue"]["value"] == 391_035_000_000.0
    assert by_item["total_revenue"]["statement_type"] == "income_statement"
    assert by_item["total_revenue"]["period_type"] == "annual"
    assert by_item["total_revenue"]["period_end"] == date(2025, 9, 30)
    assert by_item["net_income"]["value"] == 93_736_000_000.0
    assert by_item["total_assets"]["value"] == 364_980_000_000.0


def test_yfinance_transform_skips_nan_values():
    df = pd.DataFrame({pd.Timestamp("2025-09-30"): [float("nan")]}, index=["Total Revenue"])
    frames = {"income_statement_annual": df}
    rows = YFinanceFinancialsCollector._transform(frames, "AAPL")
    assert rows == []


def test_yfinance_transform_handles_missing_frames():
    assert YFinanceFinancialsCollector._transform({}, "AAPL") == []


# --- SEC EDGAR transform ---


def test_sec_edgar_transform_maps_xbrl_tags_to_canonical_names():
    raw = {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {"end": "2025-09-30", "val": 93736000000, "form": "10-K", "filed": "2025-11-01"},
                            {"end": "2025-06-30", "val": 20000000000, "form": "10-Q", "filed": "2025-08-01"},
                            {"end": "2024-09-30", "val": 5000000, "form": "10-K/A", "filed": "2024-12-01"},
                        ]
                    }
                },
                "CommonStockSharesOutstanding": {
                    "units": {"shares": [{"end": "2025-09-30", "val": 15000000000, "form": "10-K"}]}
                },
            }
        }
    }

    rows = SECEdgarCollector._transform(raw, "AAPL")
    by_period_type = {(r["line_item"], r["period_type"]): r for r in rows}

    annual = by_period_type[("net_income", "annual")]
    assert annual["value"] == 93736000000.0
    assert annual["period_end"] == date(2025, 9, 30)
    assert annual["filed_date"] == date(2025, 11, 1)

    quarterly = by_period_type[("net_income", "quarterly")]
    assert quarterly["value"] == 20000000000.0

    # 10-K/A (amendment) should be skipped — not a recognized form
    assert ("net_income", "annual") in by_period_type
    assert len([r for r in rows if r["line_item"] == "net_income"]) == 2

    shares = by_period_type[("shares_outstanding", "annual")]
    assert shares["value"] == 15000000000.0


def test_sec_edgar_transform_handles_missing_tags():
    raw = {"facts": {"us-gaap": {}}}
    assert SECEdgarCollector._transform(raw, "AAPL") == []


# --- upsert idempotency + validation (via a fake collector, no network) ---


class FakeFinancialsCollector(BaseFinancialsCollector):
    source_name = "fake"

    def __init__(self, canned_rows):
        self._canned_rows = canned_rows

    def fetch(self, symbol):
        return self._canned_rows


def _row(**overrides):
    base = dict(
        symbol="AAPL",
        statement_type="income_statement",
        period_end=date(2025, 9, 30),
        period_type="annual",
        line_item="net_income",
        value=93_736_000_000.0,
    )
    base.update(overrides)
    return base


def test_collect_and_store_is_idempotent(db_session):
    collector = FakeFinancialsCollector([_row()])
    n1 = collector.collect_and_store("AAPL", db_session)
    n2 = collector.collect_and_store("AAPL", db_session)

    assert n1 == 1 and n2 == 1
    assert db_session.query(FinancialLineItem).count() == 1


def test_collect_and_store_rejects_unknown_line_item(db_session):
    collector = FakeFinancialsCollector([_row(line_item="made_up_metric")])
    with pytest.raises(ValueError, match="not in the canonical vocabulary"):
        collector.collect_and_store("AAPL", db_session)


def test_collect_and_store_rejects_unknown_statement_type(db_session):
    collector = FakeFinancialsCollector([_row(statement_type="not_a_statement")])
    with pytest.raises(ValueError, match="Unknown statement_type"):
        collector.collect_and_store("AAPL", db_session)
