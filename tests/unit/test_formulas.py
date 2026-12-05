from financial_metrics import formulas


def test_safe_divide_normal_case():
    assert formulas.safe_divide(10, 4) == 2.5


def test_safe_divide_handles_zero_denominator():
    assert formulas.safe_divide(10, 0) is None


def test_safe_divide_handles_none_inputs():
    assert formulas.safe_divide(None, 4) is None
    assert formulas.safe_divide(10, None) is None


def test_gross_margin():
    li = {"gross_profit": 50, "total_revenue": 200}
    assert formulas.gross_margin(li) == 0.25


def test_gross_margin_missing_input_returns_none():
    assert formulas.gross_margin({"total_revenue": 200}) is None


def test_roe_and_roa():
    li = {"net_income": 100, "total_equity": 500, "total_assets": 1000}
    assert formulas.roe(li) == 0.2
    assert formulas.roa(li) == 0.1


def test_current_ratio():
    li = {"current_assets": 300, "current_liabilities": 150}
    assert formulas.current_ratio(li) == 2.0


def test_debt_to_equity():
    li = {"total_debt": 400, "total_equity": 200}
    assert formulas.debt_to_equity(li) == 2.0


def test_free_cash_flow_handles_negative_capex_sign():
    """yfinance-style: capex reported as a negative cash outflow."""
    li = {"operating_cash_flow": 100, "capital_expenditures": -30}
    assert formulas.free_cash_flow(li) == 70


def test_free_cash_flow_handles_positive_capex_sign():
    """SEC-style: capex (PaymentsToAcquirePropertyPlantAndEquipment) reported as a positive payment."""
    li = {"operating_cash_flow": 100, "capital_expenditures": 30}
    assert formulas.free_cash_flow(li) == 70


def test_fcf_margin():
    li = {"operating_cash_flow": 100, "capital_expenditures": -30, "total_revenue": 700}
    assert formulas.fcf_margin(li) == 70 / 700


def test_book_value_per_share_and_eps():
    li = {"total_equity": 1000, "net_income": 200, "shares_outstanding": 100}
    assert formulas.book_value_per_share(li) == 10.0
    assert formulas.eps_basic(li) == 2.0


def test_missing_shares_outstanding_returns_none_not_crash():
    li = {"total_equity": 1000, "net_income": 200}
    assert formulas.book_value_per_share(li) is None
    assert formulas.eps_basic(li) is None


def test_metric_functions_registry_matches_all_metric_names():
    # pe_ratio / pb_ratio are computed in engine.py (need a price), not here
    assert formulas.ALL_METRIC_NAMES == set(formulas.METRIC_FUNCTIONS) | {"pe_ratio", "pb_ratio"}
