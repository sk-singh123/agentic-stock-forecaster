"""
Pure financial ratio calculations.

Every function takes a `dict[str, float]` of canonical line items (see
database.models.financial_statement.CANONICAL_LINE_ITEMS) and returns
either a float or None (when a required input is missing or the
denominator is zero). No DB access, no network — these are unit-tested
directly with fabricated line-item dicts.
"""


def safe_divide(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def gross_margin(li: dict[str, float]) -> float | None:
    return safe_divide(li.get("gross_profit"), li.get("total_revenue"))


def operating_margin(li: dict[str, float]) -> float | None:
    return safe_divide(li.get("operating_income"), li.get("total_revenue"))


def net_margin(li: dict[str, float]) -> float | None:
    return safe_divide(li.get("net_income"), li.get("total_revenue"))


def roe(li: dict[str, float]) -> float | None:
    """Return on Equity. Uses period-end equity, not average equity (a simplification —
    average-of-two-periods is more standard but requires the prior period's data)."""
    return safe_divide(li.get("net_income"), li.get("total_equity"))


def roa(li: dict[str, float]) -> float | None:
    """Return on Assets. Same period-end-vs-average simplification as `roe`."""
    return safe_divide(li.get("net_income"), li.get("total_assets"))


def current_ratio(li: dict[str, float]) -> float | None:
    return safe_divide(li.get("current_assets"), li.get("current_liabilities"))


def debt_to_equity(li: dict[str, float]) -> float | None:
    return safe_divide(li.get("total_debt"), li.get("total_equity"))


def free_cash_flow(li: dict[str, float]) -> float | None:
    """
    Operating cash flow minus capex, in dollars (not a ratio).

    Capex sign varies by source (SEC reports a positive payment amount;
    yfinance typically reports a negative cash outflow) — we normalize
    with abs() so this is correct regardless of which source supplied it.
    """
    ocf = li.get("operating_cash_flow")
    capex = li.get("capital_expenditures")
    if ocf is None or capex is None:
        return None
    return ocf - abs(capex)


def fcf_margin(li: dict[str, float]) -> float | None:
    return safe_divide(free_cash_flow(li), li.get("total_revenue"))


def book_value_per_share(li: dict[str, float]) -> float | None:
    return safe_divide(li.get("total_equity"), li.get("shares_outstanding"))


def eps_basic(li: dict[str, float]) -> float | None:
    """Basic EPS = net income / shares outstanding. Not diluted EPS — we don't
    collect diluted share counts yet, a known limitation worth stating out loud."""
    return safe_divide(li.get("net_income"), li.get("shares_outstanding"))


# Registry: adding a new ratio is a one-line addition here, nothing else
# in the engine needs to change to pick it up.
METRIC_FUNCTIONS = {
    "gross_margin": gross_margin,
    "operating_margin": operating_margin,
    "net_margin": net_margin,
    "roe": roe,
    "roa": roa,
    "current_ratio": current_ratio,
    "debt_to_equity": debt_to_equity,
    "free_cash_flow": free_cash_flow,
    "fcf_margin": fcf_margin,
    "book_value_per_share": book_value_per_share,
    "eps_basic": eps_basic,
}

# pe_ratio / pb_ratio are computed in engine.py, not here, because they need
# a stock price — a DB lookup these pure functions deliberately don't have.
ALL_METRIC_NAMES = set(METRIC_FUNCTIONS) | {"pe_ratio", "pb_ratio"}
