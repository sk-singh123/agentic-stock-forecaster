"""VaR and classifier backtests, exposure rules, the portfolio report and the critic's notes on it."""

import copy

import numpy as np
import pandas as pd
import pytest

from risk import exposure as ex
from risk import var_backtest as vb
from risk.portfolio_risk import portfolio_objections, portfolio_risk_report


# --- coverage tests -------------------------------------------------------------

def independent(rate, n=4000, seed=0):
    return np.random.default_rng(seed).random(n) < rate


def test_kupiec_and_christoffersen_accept_the_right_rate():
    accepted = [vb.christoffersen_test(independent(0.05, seed=s), 0.05) for s in range(40)]
    assert np.mean([t["p_value"] > 0.05 for t in accepted]) > 0.85
    assert np.mean([t["independence_p"] > 0.05 for t in accepted]) > 0.85
    assert np.mean([t["conditional_coverage_p"] > 0.05 for t in accepted]) > 0.85


def test_wrong_rate_is_rejected_but_not_called_clustered():
    tests = [vb.christoffersen_test(independent(0.09, seed=s), 0.05) for s in range(20)]
    assert all(t["p_value"] < 0.01 and t["conditional_coverage_p"] < 0.01 for t in tests)
    assert np.mean([t["independence_p"] > 0.05 for t in tests]) > 0.8


def test_clustered_breaches_are_caught_even_at_the_right_rate():
    rng = np.random.default_rng(1)
    b = np.zeros(6000, dtype=bool)
    for t in range(1, 6000):
        b[t] = rng.random() < (0.45 if b[t - 1] else 0.029)
    test = vb.christoffersen_test(b, b.mean())
    assert test["p_value"] > 0.9 and test["independence_p"] < 1e-6 and test["conditional_coverage_p"] < 1e-6


def test_christoffersen_with_no_breaches_says_so():
    out = vb.christoffersen_test(np.zeros(250), 0.01)
    assert out["independence_p"] is None and out["rate"] == 0


def test_var_backtest_on_a_hand_made_series():
    r = pd.Series([0.01, -0.03, -0.05, 0.0, -0.01])
    out = vb.var_backtest(r, pd.Series(0.02, index=r.index), 0.05, pd.Series(0.035, index=r.index))
    assert out["breaches"] == 2 and out["breach_rate"] == pytest.approx(0.4)
    assert out["mean_exceedance"] == pytest.approx(0.02) and out["max_exceedance"] == pytest.approx(0.03)
    assert out["shortfall_on_breach"] == pytest.approx(0.04) and out["es_error"] == pytest.approx(0.005)


# --- classifier scores ------------------------------------------------------------

def test_classifier_report_rewards_a_real_signal_and_not_a_constant():
    rng = np.random.default_rng(2)
    p = rng.beta(1, 15, 5000)
    y = rng.random(5000) < p
    good, constant = vb.classifier_report(y, p, 0.1, -0.02 * y), vb.classifier_report(y, np.full(5000, y.mean()), 0.1)
    assert good["roc_auc"] > 0.7 > constant["roc_auc"] == 0.5 and good["brier"] < constant["brier"]
    assert good["calibration_error"] < 0.02 and good["mean_return_flagged"] < good["mean_return_unflagged"]
    assert "accuracy" not in good


def test_no_breaches_gives_no_auc():
    out = vb.classifier_report(np.zeros(100), np.full(100, 0.02), 0.1)
    assert out["roc_auc"] is None and out["breaches"] == 0


def test_confusion_and_reliability():
    c = vb.confusion_at([1, 1, 0, 0], [0.9, 0.1, 0.8, 0.2], 0.5)
    assert (c["true_positive"], c["false_negative"], c["false_positive"], c["true_negative"]) == (1, 1, 1, 1)
    assert c["hit_ratio"] == 0.5
    table = vb.reliability_table([0, 0, 1, 1], [0.1, 0.1, 0.9, 0.9], bins=2)
    assert table["observed"].tolist() == [0, 1] and vb.expected_calibration_error([0, 0, 1, 1], [0.1, 0.1, 0.9, 0.9], 2) == pytest.approx(0.1)


def test_bootstrap_difference_brackets_zero_for_the_same_model():
    rng = np.random.default_rng(3)
    p = rng.beta(1, 10, 800)
    y = rng.random(800) < p
    same = vb.bootstrap_difference(y, p, p, "roc_auc", n_boot=100)
    better = vb.bootstrap_difference(y, p, rng.random(800), "roc_auc", n_boot=200)
    assert same["difference"] == 0 and same["ci95"] == [0, 0]
    assert better["ci95"][0] > 0


# --- traffic light and exposure ------------------------------------------------------

def exceptions(count, var=0.02, days=250):
    return pd.DataFrame({"breach": [True] * count + [False] * (days - count), "var": np.linspace(0.01, 0.03, days)})


@pytest.mark.parametrize("count,colour", [(0, "green"), (4, "green"), (5, "yellow"), (9, "yellow"), (10, "red")])
def test_model_signal_matches_the_basel_zones(count, colour):
    assert ex.traffic_light(exceptions(count), today_var=0.015)["model_signal"] == colour


def test_level_signal_and_the_worse_of_two_wins():
    assert ex.traffic_light(exceptions(0), today_var=0.0295)["colour"] == "yellow"
    assert ex.traffic_light(exceptions(0), today_var=0.04)["colour"] == "red"
    assert ex.traffic_light(exceptions(12), today_var=0.011)["colour"] == "red"


def test_only_the_last_250_days_count():
    old = pd.concat([exceptions(50), exceptions(0)], ignore_index=True)
    assert ex.traffic_light(old, 0.015)["model_signal"] == "green"


def test_no_reduction_at_or_below_the_threshold():
    for p in (0.0, 0.05, 0.10):
        out = ex.recommended_exposure(p, threshold=0.10)
        assert out["exposure"] == 1.0 and out["reduce"] is False and out["cash"] == 0


def test_reduction_above_the_threshold_is_bounded():
    assert ex.recommended_exposure(0.2, threshold=0.1)["exposure"] == pytest.approx(0.8)
    assert ex.recommended_exposure(0.9, threshold=0.1, minimum=0.5)["exposure"] == 0.5
    assert ex.recommended_exposure(0.2, threshold=0.1, maximum=0.7)["exposure"] == pytest.approx(0.7)


def test_a_risk_signal_never_adds_exposure():
    assert ex.recommended_exposure(0.2, current=0.4, threshold=0.1, minimum=0.5)["exposure"] == 0.4


def test_bad_exposure_inputs():
    for kwargs in ({"p_breach": 1.5}, {"p_breach": 0.2, "minimum": 0.9, "maximum": 0.5}):
        with pytest.raises(ValueError):
            ex.recommended_exposure(**kwargs)


def test_exposure_keeps_the_risky_mix():
    weights = {"A": 0.6, "B": 0.4}
    out = ex.apply_exposure(weights, 0.8)
    assert out == pytest.approx({"A": 0.48, "B": 0.32, "CASH": 0.2}) and weights == {"A": 0.6, "B": 0.4}
    assert out["A"] / out["B"] == pytest.approx(1.5)


# --- the whole report -------------------------------------------------------------

def stock_prices(n=900, seed=0, scale=0.01):
    r = np.random.default_rng(seed).standard_t(4, (n, 3)) * scale
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=pd.bdate_range("2021-01-01", periods=n), columns=list("ABC"))


WEIGHTS = {"A": 0.5, "B": 0.3, "C": 0.2}


@pytest.fixture(scope="module")
def light_report():
    return portfolio_risk_report(stock_prices(), WEIGHTS, run_breach_model=False)


def test_light_report_has_method_2_and_marks_method_1_skipped(light_report):
    assert light_report["status"] == "ok" and light_report["breach_model"]["status"] == "skipped"
    assert light_report["exposure"]["status"] == "skipped"
    assert light_report["headline"]["var"] == light_report["var"]["fhs_evt"]["0.01"]["var"]
    lengths = {k: len(v) for k, v in light_report["chart"].items()}
    assert set(lengths.values()) == {500}


def test_report_is_json_serialisable(light_report):
    import json
    json.dumps(light_report, allow_nan=False)


def test_full_report_runs_method_1():
    pytest.importorskip("sklearn")
    report = portfolio_risk_report(stock_prices(1500, scale=0.016), WEIGHTS, run_breach_model=True)
    breach = report["breach_model"]
    assert breach["status"] == "ok" and 0 < breach["p_breach"] < 1 and breach["training_breaches"] >= 30
    assert breach["drivers"]["overall"] and "india_vix" in breach["missing_features"]
    assert report["exposure"]["status"] == "ok"
    assert ("weights_with_cash" in report["exposure"]) == report["exposure"]["reduce"]


def test_future_prices_do_not_affect_a_report_made_earlier():
    prices = stock_prices()
    changed = prices.copy()
    changed.iloc[700:] *= 3
    a, b = (portfolio_risk_report(p.iloc[:700], WEIGHTS, run_breach_model=False) for p in (prices, changed))
    assert a == b


def test_too_little_history():
    with pytest.raises(ValueError, match="more than 250"):
        portfolio_risk_report(stock_prices(200), WEIGHTS)


def test_critic_rules(light_report):
    def raised(**changes):
        report = copy.deepcopy(light_report)
        report["traffic_light"].update(colour="green", var_percentile=0.5)
        report["evt"].update(fallback=False)
        report["breach_model"] = {"status": "ok", "p_breach": 0.02, "loss": 0.02, "backtest": {"calibration_error": 0.01}}
        report["exposure"] = {"status": "ok", "exposure": 0.8}
        for key, value in changes.items():
            report[key].update(value)
        return {o["criterion"] for o in portfolio_objections(report)}

    assert raised() == set()
    assert raised(traffic_light={"colour": "red"}) == {"red_traffic_light"}
    assert raised(traffic_light={"var_percentile": 0.97}) == {"high_var"}
    assert raised(evt={"fallback": True, "reason": "x"}) == {"evt_fallback"}
    assert raised(breach_model={"p_breach": 0.3}) == {"breach_probability"}
    assert raised(breach_model={"backtest": {"calibration_error": 0.2}}) == {"poor_calibration"}
    assert raised(breach_model={"status": "skipped", "reason": "only 4 days...; at least 30 needed to train"}) == {"too_few_breaches"}
    assert raised(breach_model={"status": "skipped", "reason": "light mode"}) == set()
    assert portfolio_objections({"status": "skipped"}) == [] == portfolio_objections({})


def test_risk_node_without_a_portfolio_reports_a_skipped_step():
    from unittest.mock import MagicMock, patch

    from agents.nodes.risk_node import make_risk_node
    with patch("risk.engine.RiskEngine"):
        out = make_risk_node(MagicMock())({"shortlist": [], "portfolio": {"status": "not_built"}})
    assert out["portfolio_risk"]["status"] == "skipped" and "no draft portfolio" in out["skipped_steps"]["portfolio_risk"]
