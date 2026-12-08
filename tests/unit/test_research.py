"""Research code: no look-ahead, correct drift/cost accounting, and the statistics helpers."""

import numpy as np
import pandas as pd
import pytest

from config.market_universe import MARKET_UNIVERSE
from research.forecast_study import MAX_H, MIN_TRAIN, STEP, origin_positions, score
from research.forecast_summary import panel_dm, return_scores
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


# --- forecast study -------------------------------------------------------------

def test_forecast_windows_never_overlap_and_always_have_outcomes():
    positions = origin_positions(2200, 48)
    assert set(np.diff(positions)) == {STEP} and STEP > MAX_H
    assert positions[-1] + MAX_H == 2199 and positions[0] >= MIN_TRAIN
    with pytest.raises(ValueError, match="not enough history"):
        origin_positions(1000, 48)


def test_scores_line_up_with_the_right_future_day():
    from forecasting import registry
    logp = np.cumsum(np.random.default_rng(0).normal(0, 0.01, 900)) + 5
    series = pd.Series(np.exp(logp), index=pd.bdate_range("2020-01-01", periods=900))
    t = 800
    for name in ("naive", "garch", "mc_gbm"):
        rows = {r["h"]: r for r in score(registry.create(name).fit(series.iloc[:t + 1]).predict(MAX_H), logp, t)}
        for h in (1, 20):
            expected = np.sum(np.diff(logp[t:t + h + 1]) ** 2) if name == "garch" else logp[t + h] - logp[t]
            assert rows[h]["actual"] == pytest.approx(expected)


def _fake_errors(edge, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(36):
        for country in ("US", "India"):
            for symbol in ("A", "B", "C"):
                actual = rng.normal(0, 0.05)
                for model, forecast in (("naive", 0.0), ("arima", edge * actual)):
                    rows.append({"group": "return", "model": model, "h": 10, "origin_id": k, "country": country,
                                 "symbol": f"{country}{symbol}", "forecast": forecast, "actual": actual, "scale": 0.01, "vol60": rng.random(), "crps": abs(forecast - actual),
                                 "loss": abs(forecast - actual) / 0.01, **{f"{s}_{q}": v for s, v in (("lower", -0.1), ("upper", 0.1)) for q in (80, 95)}})
    return pd.DataFrame(rows)


def test_study_calls_a_real_edge_better_and_a_fake_one_no_different():
    assert panel_dm(_fake_errors(0.3), "loss", ["arima"], ["naive"], [10])[0]["verdict"] == "better"
    assert panel_dm(_fake_errors(-0.3), "loss", ["arima"], ["naive"], [10])[0]["verdict"] == "worse"
    noise = _fake_errors(0.0)
    noise.loc[noise.model == "arima", "forecast"] = np.random.default_rng(2).normal(0, 0.003, (noise.model == "arima").sum())
    noise["loss"] = (noise.forecast - noise.actual).abs() / 0.01
    result = panel_dm(noise, "loss", ["arima"], ["naive"], [10])[0]
    assert result["verdict"] == "no difference" and result["n"] == 36  # one observation per month, not per stock


def test_return_scores():
    table = return_scores(_fake_errors(0.3)).set_index("model")
    assert table.loc["arima", "vs_naive"] == pytest.approx(0.7) and table.loc["arima", "direction"] == 1
    assert np.isnan(table.loc["naive", "direction"]) and table.loc["arima", "rank_ic"] == pytest.approx(1)


# --- strategies and VaR ----------------------------------------------------------

def test_strategy_weights_use_no_future_prices_and_respect_the_cap():
    from research.strategy_study import CAP, decision_weights
    rng = np.random.default_rng(3)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, (700, 6)), axis=0)),
                          index=pd.bdate_range("2021-01-01", periods=700), columns=list("ABCDEF"))
    forecasts = pd.DataFrame({m: rng.normal(0.01, 0.02, 6) for m in ("arima", "cnn_lstm", "gnn_lstm")}, index=list("ABCDEF"))
    changed = prices.copy()
    changed.iloc[501:] *= 4
    a, b = (decision_weights(p, 500, forecasts, 0.04) for p in (prices, changed))
    assert set(a) == {"equal_weight", "min_variance", "risk_parity", "min_cvar", "max_sharpe_momentum", "max_sharpe_arima",
                      "max_sharpe_cnn_lstm", "max_sharpe_gnn_lstm"}
    for name in a:
        pd.testing.assert_series_equal(a[name], b[name])
        assert a[name].sum() == pytest.approx(1) and a[name].max() <= CAP + 1e-6


def test_var_study_portfolio_weights_use_only_earlier_prices():
    from research.var_study import portfolio_weights
    prices = pd.DataFrame(100 * np.exp(np.cumsum(np.random.default_rng(4).normal(0, 0.012, (500, 5)), axis=0)),
                          index=pd.bdate_range("2021-01-01", periods=500), columns=list("ABCDE"))
    changed = prices.copy()
    changed.iloc[400:] *= 3
    a, b = (portfolio_weights(p, prices.index[400], 0.04) for p in (prices, changed))
    for name in a:
        pd.testing.assert_series_equal(a[name], b[name])


def test_tick_loss_is_lowest_at_the_true_quantile():
    from research.var_study import tick_loss
    r = np.random.default_rng(5).normal(0, 0.01, 50_000)
    losses = {v: tick_loss(r, v, 0.05) for v in (0.012, 0.01645, 0.021)}
    assert min(losses, key=losses.get) == 0.01645


def test_sharpe_uses_the_risk_free_rate():
    from research.stats import excess
    r = np.full(252, 0.04 / 252) + np.random.default_rng(6).normal(0, 0.01, 252)
    assert sharpe(excess(r, 0.04)) < sharpe(r)
