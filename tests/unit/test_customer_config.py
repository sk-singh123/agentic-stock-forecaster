"""Per-customer config and holdings import: onboarding a firm without touching code."""

from datetime import date

import pytest
from pydantic import ValidationError

from customers.config import CustomerConfig, load_customer, load_holdings

SAMPLE = "customers/sample-advisory/customer.toml"


def test_sample_customer_loads_into_one_agent_request_per_market():
    config = load_customer(SAMPLE)
    requests = config.agent_requests(date(2026, 12, 4))
    assert set(requests) == {"India", "US"}
    india = requests["India"]
    assert india.benchmark == "^NSEI" and india.max_weight == 0.25 and india.risk_preference == "Conservative"
    assert india.start_date == date(2023, 12, 1) and india.horizon == 10


def test_a_cap_that_can_never_fill_the_book_is_refused_at_load_time():
    with pytest.raises(ValidationError, match="3 stocks with a 20% cap can never add up to 100%"):
        CustomerConfig(name="x", report={"output_dir": "r"}, risk={"max_weight": 0.2},
                       markets=[{"country": "US", "benchmark": "SPY", "universe": ["AAPL", "MSFT", "KO"]}])


def test_holdings_become_weights_by_market_value():
    weights = load_holdings(load_customer(SAMPLE))
    assert sum(weights.values()) == pytest.approx(1.0)
    # ITC: 600 x 452.30 is the biggest position in the sample export
    assert max(weights, key=weights.get) == "ITC.NS"


def test_wrong_holdings_column_names_the_fix(tmp_path):
    (tmp_path / "holdings.csv").write_text("Symbol,Quantity,Price\nTCS.NS,10,4100\n")
    (tmp_path / "customer.toml").write_text(
        'name = "t"\n[report]\noutput_dir = "r"\n[holdings]\nfile = "holdings.csv"\nsymbol_column = "Scrip"\n'
        '[[markets]]\ncountry = "India"\nbenchmark = "^NSEI"\nuniverse = ["TCS.NS", "INFY.NS", "ITC.NS", "SBIN.NS"]\n')
    with pytest.raises(ValueError, match=r"no column\(s\) \['Scrip', 'price', 'quantity'\].*customer.toml"):
        load_holdings(load_customer(tmp_path / "customer.toml"))


def test_non_numeric_quantity_points_at_the_line(tmp_path):
    (tmp_path / "h.csv").write_text("Scrip,Qty,LTP\nTCS.NS,ten,4100\n")
    config = CustomerConfig(name="t", report={"output_dir": "r"}, folder=tmp_path,
                            holdings={"file": "h.csv", "symbol_column": "Scrip", "quantity_column": "Qty",
                                      "price_column": "LTP"},
                            markets=[{"country": "India", "benchmark": "^NSEI",
                                      "universe": ["TCS.NS", "INFY.NS", "ITC.NS", "SBIN.NS"]}])
    with pytest.raises(ValueError, match="line 2"):
        load_holdings(config)
