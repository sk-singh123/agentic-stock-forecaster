import numpy as np
import pandas as pd
import pytest

from portfolio.significance import bootstrap_cagr_ci, bootstrap_sharpe_ci, paired_bootstrap_comparison


def _synthetic_returns(n=500, mean=0.0005, vol=0.01, seed=0):
    rng = np.random.RandomState(seed)
    return pd.Series(rng.normal(mean, vol, n))


# --- bootstrap_sharpe_ci ---------------------------------------------

def test_bootstrap_sharpe_ci_contains_point_estimate():
    returns = _synthetic_returns(seed=1)
    result = bootstrap_sharpe_ci(returns, random_state=42)
    assert result["ci_low"] <= result["point_estimate"] <= result["ci_high"]


def test_bootstrap_sharpe_ci_widens_with_fewer_observations():
    # A shorter series should generally produce a WIDER confidence interval
    # (less data, more uncertainty) — a real, checkable property of any
    # honest bootstrap, not just "the code runs."
    long_returns = _synthetic_returns(n=1000, seed=2)
    short_returns = _synthetic_returns(n=100, seed=2)  # same generator, fewer draws

    long_result = bootstrap_sharpe_ci(long_returns, block_size=10, random_state=42)
    short_result = bootstrap_sharpe_ci(short_returns, block_size=10, random_state=42)

    long_width = long_result["ci_high"] - long_result["ci_low"]
    short_width = short_result["ci_high"] - short_result["ci_low"]
    assert short_width > long_width


def test_bootstrap_sharpe_ci_coverage_is_approximately_correct():
    """
    The actual statistical validity check, not just a sanity check: draw
    returns from a KNOWN distribution (so the TRUE Sharpe is known
    analytically), build a 95% CI many times from independent samples, and
    confirm the true Sharpe falls inside the CI roughly 95% of the time
    (allowing real simulation slack — this is NOT expected to be exact).
    """
    true_mean, true_vol = 0.0008, 0.012
    true_sharpe = (true_mean / true_vol) * np.sqrt(252)  # analytical Sharpe of the generating process

    n_trials = 40  # enough to check coverage is in the right ballpark without a slow test
    hits = 0
    rng = np.random.RandomState(0)
    for trial in range(n_trials):
        # i.i.d. draws here (not autocorrelated) — block bootstrap should
        # still work fine on i.i.d. data, it just doesn't need to.
        sample = pd.Series(rng.normal(true_mean, true_vol, 400))
        result = bootstrap_sharpe_ci(sample, n_bootstrap=500, block_size=10, random_state=trial)
        if result["ci_low"] <= true_sharpe <= result["ci_high"]:
            hits += 1

    coverage = hits / n_trials
    # Expect ~95%, allow a wide band given only 40 trials (binomial noise on
    # a small number of trials) — this catches "the bootstrap is badly
    # broken" (e.g. coverage of 50%), not "coverage is 93% vs 95%."
    assert coverage >= 0.75, f"Coverage {coverage:.0%} is too far from the expected ~95% — bootstrap may be broken"


def test_bootstrap_sharpe_ci_raises_on_insufficient_data():
    returns = _synthetic_returns(n=10, seed=1)
    with pytest.raises(ValueError, match="need at least"):
        bootstrap_sharpe_ci(returns, block_size=20)


# --- bootstrap_cagr_ci -------------------------------------------------

def test_bootstrap_cagr_ci_contains_point_estimate():
    returns = _synthetic_returns(seed=3)
    result = bootstrap_cagr_ci(returns, random_state=42)
    assert result["ci_low"] <= result["point_estimate"] <= result["ci_high"]


def test_bootstrap_cagr_ci_excludes_zero_for_strong_positive_drift():
    # A clearly, strongly positive-drift series should produce a CI that
    # doesn't include a 0% CAGR.
    returns = _synthetic_returns(n=500, mean=0.003, vol=0.005, seed=4)  # strong, low-noise drift
    result = bootstrap_cagr_ci(returns, random_state=42)
    assert result["excludes_zero"]
    assert result["ci_low"] > 0


# --- paired_bootstrap_comparison ----------------------------------------

def test_paired_comparison_identical_series_shows_no_significant_difference():
    # The SAME return series compared against itself: since this is a
    # PAIRED bootstrap (same resampled indices for both), every replicate
    # produces an EXACT tie (m_a == m_b), not independent draws that
    # happen to often agree — so prob_a_better is exactly 0 (never
    # strictly greater), not ~0.5. That it's a hard 0, not noisy-around-
    # 0.5, is itself the confirmation the pairing is actually preserved.
    returns = _synthetic_returns(seed=5)
    result = paired_bootstrap_comparison(returns, returns, metric="sharpe", random_state=42)
    assert result["point_diff"] == pytest.approx(0.0, abs=1e-9)
    assert not result["significant"]
    assert result["prob_a_better"] == 0.0
    assert result["ci_low"] == pytest.approx(0.0, abs=1e-9)
    assert result["ci_high"] == pytest.approx(0.0, abs=1e-9)


def test_paired_comparison_detects_a_clear_real_difference():
    # Strategy A: strong positive drift, low noise. Strategy B: zero drift,
    # same noise level. This difference should be clearly, reliably detected.
    rng = np.random.RandomState(6)
    n = 500
    returns_a = pd.Series(rng.normal(0.002, 0.005, n))
    returns_b = pd.Series(rng.normal(0.0, 0.005, n))

    result = paired_bootstrap_comparison(returns_a, returns_b, metric="sharpe", random_state=42)
    assert result["significant"]
    assert result["point_diff"] > 0
    assert result["prob_a_better"] > 0.9


def test_paired_comparison_requires_equal_length():
    a = _synthetic_returns(n=100, seed=1)
    b = _synthetic_returns(n=200, seed=2)
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap_comparison(a, b)


def test_paired_comparison_rejects_invalid_metric():
    a = _synthetic_returns(seed=1)
    b = _synthetic_returns(seed=2)
    with pytest.raises(ValueError, match="'sharpe' or 'cagr'"):
        paired_bootstrap_comparison(a, b, metric="not_a_metric")


def test_paired_comparison_cagr_metric_runs():
    rng = np.random.RandomState(7)
    a = pd.Series(rng.normal(0.001, 0.01, 400))
    b = pd.Series(rng.normal(0.0005, 0.01, 400))
    result = paired_bootstrap_comparison(a, b, metric="cagr", random_state=42)
    assert "point_diff" in result
    assert result["metric"] == "cagr"