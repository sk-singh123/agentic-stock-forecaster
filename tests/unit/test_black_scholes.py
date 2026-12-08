import numpy as np
import pandas as pd
import pytest

from forecasting import registry
from pricing import black_scholes as bs

ARGS = dict(spot=100.0, strike=105.0, years=0.5, rate=0.04, sigma=0.25, dividend=0.01)


def test_textbook_value():
    # Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10%, sigma=20%, T=0.5.
    assert bs.price(42, 40, 0.5, 0.10, 0.20) == pytest.approx(4.76, abs=0.005)
    assert bs.price(42, 40, 0.5, 0.10, 0.20, kind="put") == pytest.approx(0.81, abs=0.005)


def test_put_call_parity():
    a = ARGS
    parity = a["spot"] * np.exp(-a["dividend"] * a["years"]) - a["strike"] * np.exp(-a["rate"] * a["years"])
    assert bs.price(**a) - bs.price(**a, kind="put") == pytest.approx(parity)


@pytest.mark.parametrize("kind", bs.KINDS)
def test_greeks_match_finite_differences(kind):
    g = bs.greeks(**ARGS, kind=kind)

    def bump(key, e):
        up, down = ({**ARGS, key: ARGS[key] + s * e} for s in (1, -1))
        return (bs.price(**up, kind=kind) - bs.price(**down, kind=kind)) / (2 * e)

    assert g["delta"] == pytest.approx(bump("spot", 1e-4), rel=1e-5)
    assert g["vega"] == pytest.approx(bump("sigma", 1e-5), rel=1e-5)
    assert g["rho"] == pytest.approx(bump("rate", 1e-5), rel=1e-5)
    assert g["theta"] == pytest.approx(-bump("years", 1e-5), rel=1e-5)
    e = 0.01
    second = (bs.price(**{**ARGS, "spot": 100 + e}, kind=kind) - 2 * bs.price(**ARGS, kind=kind)
              + bs.price(**{**ARGS, "spot": 100 - e}, kind=kind)) / e ** 2
    assert g["gamma"] == pytest.approx(second, rel=1e-3)


@pytest.mark.parametrize("kind", bs.KINDS)
@pytest.mark.parametrize("sigma", [0.05, 0.3, 1.2])
def test_implied_volatility_round_trip(kind, sigma):
    a = {**ARGS, "sigma": sigma}
    value = bs.price(**a, kind=kind)
    a.pop("sigma")
    assert bs.implied_volatility(value, **a, kind=kind) == pytest.approx(sigma, abs=1e-5)


def test_implied_volatility_refuses_arbitrage_prices():
    with pytest.raises(ValueError, match="no-arbitrage"):
        bs.implied_volatility(200.0, 100, 100, 0.5, 0.04)


def test_monte_carlo_agrees_with_the_formula():
    for kind in bs.KINDS:
        mc = bs.monte_carlo_price(**ARGS, kind=kind)
        assert abs(mc["price"] - bs.price(**ARGS, kind=kind)) < 4 * mc["standard_error"]


def test_expired_option_is_worth_its_payoff():
    assert bs.price(110, 100, 0.0, 0.04, 0.2) == 10
    assert bs.price(90, 100, 0.0, 0.04, 0.2) == 0
    with pytest.raises(ValueError):
        bs.greeks(100, 100, 0.0, 0.04, 0.2)


def test_bad_inputs():
    for kwargs in ({"kind": "swap"}, {"spot": -1}, {"sigma": -0.1}):
        with pytest.raises(ValueError):
            bs.price(**{**ARGS, **kwargs})


def test_prices_options_on_model_forecasts():
    r = np.random.default_rng(0).normal(0.0003, 0.015, 800)
    series = pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2020-01-01", periods=800))
    quotes = {m: bs.price_on_forecast(registry.create(m).fit(series).predict(20), 20, rate=0.04)
              for m in ("garch", "mc_gbm", "mc_bootstrap")}
    for q in quotes.values():
        assert q["strike"] == q["spot"] and 0.15 < q["volatility"] < 0.35 and 0.4 < q["delta"] < 0.7
    with pytest.raises(ValueError, match="needs a volatility"):
        bs.price_on_forecast(registry.create("naive").fit(series).predict(20), 20, 0.04)


def test_option_price_does_not_depend_on_expected_return():
    """Two stocks with the same volatility and opposite trends have the same option price. That's why this isn't a forecaster."""
    r = np.random.default_rng(1).normal(0, 0.015, 800)
    quotes = []
    for drift in (-0.002, 0.002):
        s = pd.Series(100 * np.exp(np.cumsum(r + drift)), index=pd.bdate_range("2020-01-01", periods=800))
        q = bs.price_on_forecast(registry.create("mc_gbm").fit(s).predict(20), 20, 0.04)
        quotes.append(q["price"] / q["spot"])
    assert quotes[0] == pytest.approx(quotes[1], rel=1e-6)


def test_compare_with_market():
    quotes = pd.DataFrame([{"strike": 100.0, "years": 0.25, "kind": "call", "mid": bs.price(100, 100, 0.25, 0.04, 0.30)},
                           {"strike": 100.0, "years": 0.25, "kind": "call", "mid": 500.0}])
    out = bs.compare_with_market(quotes, 100, 0.04, model_volatility=0.25)
    assert out["implied_minus_model"].iloc[0] == pytest.approx(0.05, abs=1e-6)
    assert np.isnan(out["implied_volatility"].iloc[1])
