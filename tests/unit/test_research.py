"""Research code: no look-ahead, correct drift/cost accounting, and the statistics helpers."""

import numpy as np
import pandas as pd
import pytest

from config.market_universe import MARKET_UNIVERSE
from research.portfolio_backtest import month_starts, selector_weights, simulate, wilson
from research.stats import block_bootstrap_ci, diebold_mariano, holm, max_drawdown, sharpe


@pytest.fixture
def us_prices():
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2018-01-01", "2021-06-30")
    symbols = list(dict.fromkeys(s for sector in MARKET_UNIVERSE["US"].values() for s in sector))
    walks = np.exp(np.cumsum(rng.normal(0.0003, 0.012, (len(dates), len(symbols))), axis=0)) * 100
    return pd.DataFrame(walks, index=dates, columns=symbols)


def test_future_prices_cannot_change_a_past_decision(us_prices):
    decisions = month_starts(us_prices.index, "2020-03-01")[:4]
    before, _ = selector_weights(us_prices, "US", decisions, 5, "Balanced", 0.3)
    shocked = us_prices.copy()
    shocked.loc[shocked.index >= decisions[-1], "AAPL"] *= 3  # a huge move from the last decision day on
    after, _ = selector_weights(shocked, "US", decisions, 5, "Balanced", 0.3)
    assert before == after


def test_weights_trade_the_session_after_the_decision_and_then_drift():
    dates = pd.bdate_range("2024-01-01", periods=6)
    prices = pd.DataFrame({"A": [100, 100, 110, 121, 121, 121], "B": [100, 100, 100, 100, 100, 100]}, index=dates,
                          dtype=float)
    result = simulate(prices, {dates[0]: {"A": 0.5, "B": 0.5}}, [dates[0]], cost_bps=0)
    returns = result["returns"]
    assert returns.index[0] == dates[1]               # decided on day 0, traded at day 1's close
    assert returns.loc[dates[2]] == pytest.approx(0.05)
    # after A rises 10%, it is 55/105 of the book, so the next 10% rise adds 5.238%, not 5%
    assert returns.loc[dates[3]] == pytest.approx(0.1 * 55 / 105)


def test_costs_are_charged_on_traded_weight_from_drifted_holdings():
    dates = pd.bdate_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"A": [100, 100, 200, 200, 200], "B": [100.0] * 5}, index=dates)
    plan = {dates[0]: {"A": 0.5, "B": 0.5}, dates[2]: {"A": 0.5, "B": 0.5}}
    result = simulate(prices, plan, [dates[0], dates[2]], cost_bps=100)
    # A doubled, so holdings drifted to 2/3 : 1/3; going back to 50:50 trades 1/3 of the book
    assert result["turnover"] == pytest.approx(1 / 6)
    assert result["returns"].loc[dates[3]] == pytest.approx(-(1 / 3) * 0.01)


def test_holm_adjusts_and_keeps_order():
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_diebold_mariano_detects_a_clearly_better_model_and_not_a_tie():
    rng = np.random.default_rng(0)
    better = diebold_mariano(rng.normal(-0.5, 0.3, 40))
    tie = diebold_mariano(rng.normal(0.0, 0.3, 40))
    assert better["p_value"] < 0.001 and better["mean_diff"] < 0
    assert tie["p_value"] > 0.05


def test_too_few_points_returns_no_test():
    assert np.isnan(diebold_mariano(np.array([0.1, -0.2, 0.3]))["p_value"])


def test_bootstrap_interval_brackets_the_estimate():
    returns = pd.Series(np.random.default_rng(1).normal(0.0005, 0.01, 750))
    point, low, high = block_bootstrap_ci(returns, sharpe, n_boot=400)
    assert low < point < high


def test_max_drawdown_of_a_known_path():
    assert max_drawdown(np.array([0.10, -0.50, 0.20])) == pytest.approx(-0.5)


def test_wilson_interval_for_a_coin():
    low, high = wilson(45, 90)
    assert low < 0.5 < high and high - low < 0.22
