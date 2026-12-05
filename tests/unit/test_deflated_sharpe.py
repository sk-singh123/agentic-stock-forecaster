import numpy as np
import pandas as pd
import pytest

from portfolio.significance import deflated_sharpe_ratio


def _returns(n=500, mean=0.0008, vol=0.01, seed=0):
    return pd.Series(np.random.RandomState(seed).normal(mean, vol, n))


# --- the core property the whole method exists for -----------------------

def test_dsr_decreases_as_n_trials_increases():
    returns = _returns(seed=1)
    dsr_1 = deflated_sharpe_ratio(returns, n_trials=1)
    dsr_10 = deflated_sharpe_ratio(returns, n_trials=10)
    dsr_100 = deflated_sharpe_ratio(returns, n_trials=100)

    assert dsr_1["deflated_sharpe_ratio"] > dsr_10["deflated_sharpe_ratio"] > dsr_100["deflated_sharpe_ratio"]


def test_expected_max_sharpe_increases_with_n_trials():
    returns = _returns(seed=2)
    result_10 = deflated_sharpe_ratio(returns, n_trials=10)
    result_100 = deflated_sharpe_ratio(returns, n_trials=100)
    assert result_100["expected_max_sharpe_from_trials"] > result_10["expected_max_sharpe_from_trials"]


def test_single_trial_has_zero_expected_max_sharpe():
    returns = _returns(seed=3)
    result = deflated_sharpe_ratio(returns, n_trials=1)
    assert result["expected_max_sharpe_from_trials"] == 0.0


# --- a genuinely skillful strategy should still look good, even deflated ---

def test_strong_consistent_edge_survives_modest_deflation():
    returns = _returns(n=1000, mean=0.002, vol=0.005, seed=4)
    result = deflated_sharpe_ratio(returns, n_trials=5)
    assert result["deflated_sharpe_ratio"] > 0.95


def test_pure_noise_with_many_trials_shows_low_confidence():
    returns = _returns(n=300, mean=0.0, vol=0.01, seed=5)
    result = deflated_sharpe_ratio(returns, n_trials=50)
    assert result["deflated_sharpe_ratio"] < 0.95


# --- non-normality actually changes the result, not ignored --------------

def test_skewed_returns_produce_different_variance_than_symmetric():
    rng = np.random.RandomState(6)
    symmetric = pd.Series(rng.normal(0.001, 0.01, 500))
    skewed_component = rng.normal(0.0015, 0.005, 480)
    crash_component = rng.normal(-0.08, 0.02, 20)
    skewed = pd.Series(np.concatenate([skewed_component, crash_component]))

    result_symmetric = deflated_sharpe_ratio(symmetric, n_trials=10)
    result_skewed = deflated_sharpe_ratio(skewed, n_trials=10)

    assert abs(result_skewed["skew"]) > abs(result_symmetric["skew"])
    assert result_symmetric["deflated_sharpe_ratio"] != pytest.approx(result_skewed["deflated_sharpe_ratio"], abs=1e-6)


# --- validation --------------------------------------------------------

def test_too_few_observations_raises():
    returns = _returns(n=5, seed=1)
    with pytest.raises(ValueError, match="reasonably-sized sample"):
        deflated_sharpe_ratio(returns, n_trials=1)


def test_invalid_n_trials_raises():
    returns = _returns(seed=1)
    with pytest.raises(ValueError, match="n_trials must be"):
        deflated_sharpe_ratio(returns, n_trials=0)


def test_zero_volatility_raises():
    returns = pd.Series([0.001] * 50)
    with pytest.raises(ValueError, match="near-zero volatility"):
        deflated_sharpe_ratio(returns, n_trials=1)


def test_explicit_sharpe_std_across_trials_is_used_when_provided():
    returns = _returns(seed=7)
    default_result = deflated_sharpe_ratio(returns, n_trials=20)
    custom_result = deflated_sharpe_ratio(returns, n_trials=20, sharpe_std_across_trials=1.0)
    assert default_result["expected_max_sharpe_from_trials"] != custom_result["expected_max_sharpe_from_trials"]