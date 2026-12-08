import numpy as np
import pandas as pd
import pytest

from portfolio.optimizer import equal_weight, max_sharpe, min_variance, risk_parity
from portfolio.metrics import portfolio_volatility, risk_contributions


# --- equal_weight -----------------------------------------------------

def test_equal_weight_sums_to_one_and_is_uniform():
    w = equal_weight(["AAPL", "MSFT", "GOOGL", "NVDA"])
    assert w.sum() == pytest.approx(1.0)
    assert w.to_numpy() == pytest.approx(np.full(4, 0.25))


def test_equal_weight_empty_list():
    w = equal_weight([])
    assert len(w) == 0


# --- min_variance: checked against the closed-form 2-asset solution ---

def _two_asset_min_var_closed_form(var1, var2, cov12):
    # Standard closed-form unconstrained (but long-only-compatible here)
    # minimum-variance weight for asset 1 in a 2-asset portfolio.
    w1 = (var2 - cov12) / (var1 + var2 - 2 * cov12)
    return w1, 1 - w1


def test_min_variance_matches_two_asset_closed_form():
    # Two assets: asset A is calmer (lower variance) than asset B, with
    # modest positive correlation — a textbook case with an interior
    # (non-boundary) closed-form solution, so the numerical optimizer's
    # answer should match the formula, not just "look reasonable."
    std_a, std_b, corr = 0.10, 0.25, 0.3
    var_a, var_b = std_a**2, std_b**2
    cov_ab = corr * std_a * std_b

    cov_matrix = pd.DataFrame(
        [[var_a, cov_ab], [cov_ab, var_b]], index=["A", "B"], columns=["A", "B"]
    )
    w = min_variance(cov_matrix)

    expected_wa, expected_wb = _two_asset_min_var_closed_form(var_a, var_b, cov_ab)
    assert w["A"] == pytest.approx(expected_wa, abs=1e-4)
    assert w["B"] == pytest.approx(expected_wb, abs=1e-4)
    assert w.sum() == pytest.approx(1.0)


def test_min_variance_favors_lower_volatility_asset():
    # Without doing the exact closed-form math, a sanity check anyone
    # reviewing this code should be able to verify by inspection: the much
    # calmer asset should get the bigger weight.
    cov_matrix = pd.DataFrame(
        {"CALM": [0.01, 0.0], "VOLATILE": [0.0, 0.09]}, index=["CALM", "VOLATILE"]
    )
    w = min_variance(cov_matrix)
    assert w["CALM"] > w["VOLATILE"]


def test_min_variance_single_asset_is_fully_allocated():
    cov_matrix = pd.DataFrame([[0.05]], index=["A"], columns=["A"])
    w = min_variance(cov_matrix)
    assert w["A"] == pytest.approx(1.0)


# --- max_sharpe ---------------------------------------------------------

def test_max_sharpe_favors_higher_return_same_risk_asset():
    # Two assets with IDENTICAL risk but different expected return — Sharpe
    # optimization should put everything (or nearly everything) into the
    # higher-return one, since risk is a wash between them.
    expected_returns = pd.Series({"HIGH": 0.15, "LOW": 0.05})
    cov_matrix = pd.DataFrame(
        {"HIGH": [0.04, 0.0], "LOW": [0.0, 0.04]}, index=["HIGH", "LOW"]
    )
    w = max_sharpe(expected_returns, cov_matrix)
    assert w["HIGH"] > w["LOW"]
    assert w.sum() == pytest.approx(1.0)


def test_max_sharpe_requires_matching_symbol_order():
    expected_returns = pd.Series({"A": 0.1, "B": 0.05})
    cov_matrix = pd.DataFrame({"B": [0.04, 0.0], "A": [0.0, 0.04]}, index=["B", "A"])
    with pytest.raises(ValueError, match="same symbol order"):
        max_sharpe(expected_returns, cov_matrix)


# --- risk_parity ---------------------------------------------------------

def test_risk_parity_equalizes_risk_contribution():
    # A calm and a volatile asset with zero correlation between them — risk
    # parity should give the volatile one a smaller weight so both end up
    # contributing roughly equally to total portfolio risk.
    cov_matrix = pd.DataFrame(
        {"CALM": [0.01, 0.0], "VOLATILE": [0.0, 0.09]}, index=["CALM", "VOLATILE"]
    )
    w = risk_parity(cov_matrix)
    contributions = risk_contributions(w, cov_matrix)
    assert contributions["CALM"] == pytest.approx(contributions["VOLATILE"], abs=1e-3)
    assert w["CALM"] > w["VOLATILE"]  # the calmer asset needs a BIGGER weight to match risk


# --- constraints (max_weight / min_weight), shared across strategies ----

def test_max_weight_constraint_is_respected():
    # Without a cap, max_sharpe would put ~100% into the clearly-better asset.
    # With a 40% cap, no symbol should exceed it, and the remainder must go
    # somewhere else (weights still sum to 1).
    expected_returns = pd.Series({"BEST": 0.30, "OK": 0.05, "MEH": 0.02})
    cov_matrix = pd.DataFrame(
        np.diag([0.04, 0.04, 0.04]), index=["BEST", "OK", "MEH"], columns=["BEST", "OK", "MEH"]
    )
    w = max_sharpe(expected_returns, cov_matrix, max_weight=0.4)
    assert w.max() <= 0.4 + 1e-6
    assert w.sum() == pytest.approx(1.0)
    assert w["BEST"] == pytest.approx(0.4, abs=1e-3)  # capped at the ceiling, as expected


def test_infeasible_bounds_raise_clear_error():
    cov_matrix = pd.DataFrame(np.eye(3), index=["A", "B", "C"], columns=["A", "B", "C"])
    with pytest.raises(ValueError, match="Infeasible"):
        min_variance(cov_matrix, max_weight=0.2)  # 3 * 0.2 = 0.6 < 1.0, can never sum to 1


def test_negative_min_weight_rejected():
    cov_matrix = pd.DataFrame(np.eye(2), index=["A", "B"], columns=["A", "B"])
    with pytest.raises(ValueError, match="long-only"):
        min_variance(cov_matrix, min_weight=-0.1)


# --- portfolio_volatility sanity check (used inside max_sharpe/risk_parity) ---

def test_portfolio_volatility_equal_weight_uncorrelated_assets():
    # Two identical, uncorrelated assets at 50/50: portfolio variance is
    # exactly half of either asset's own variance — a clean, hand-checkable case.
    weights = pd.Series({"A": 0.5, "B": 0.5})
    cov_matrix = pd.DataFrame({"A": [0.04, 0.0], "B": [0.0, 0.04]}, index=["A", "B"])
    vol = portfolio_volatility(weights, cov_matrix)
    expected_variance = 0.5**2 * 0.04 + 0.5**2 * 0.04  # cross term is 0, uncorrelated
    assert vol == pytest.approx(np.sqrt(expected_variance))

# --- Ledoit-Wolf covariance and the efficient frontier -----------------

def _returns(n=120, k=10, seed=0):
    rng = np.random.default_rng(seed)
    market = rng.normal(0, 0.01, (n, 1))
    return pd.DataFrame(market + rng.normal(0, 0.012, (n, k)), columns=[f"S{i}" for i in range(k)])


def test_ledoit_wolf_is_better_conditioned_and_closer_to_the_truth():
    from portfolio.optimizer import ledoit_wolf_covariance
    truth = (np.full((10, 10), 0.01 ** 2) + np.eye(10) * 0.012 ** 2) * 252
    errors = []
    for seed in range(40):
        r = _returns(60, seed=seed)
        shrunk, sample = ledoit_wolf_covariance(r), r.cov() * 252
        assert np.linalg.cond(shrunk) < np.linalg.cond(sample) and 0 < shrunk.attrs["shrinkage"] < 1
        errors.append([np.linalg.norm(shrunk - truth), np.linalg.norm(sample - truth)])
    shrunk_error, sample_error = np.mean(errors, axis=0)
    assert shrunk_error < sample_error


def test_ledoit_wolf_matches_sample_with_lots_of_data():
    from portfolio.optimizer import ledoit_wolf_covariance
    r = _returns(20_000)
    assert np.allclose(ledoit_wolf_covariance(r), r.cov() * 252, rtol=0.05)


def test_efficient_frontier_is_monotone_and_bounded():
    from portfolio.optimizer import efficient_frontier, ledoit_wolf_covariance
    cov = ledoit_wolf_covariance(_returns())
    mu = pd.Series(np.linspace(0.02, 0.20, 10), index=cov.columns)
    frontier = efficient_frontier(mu, cov, n_points=12, risk_free_rate=0.03, max_weight=0.3)
    weights = frontier[list(cov.columns)]
    assert np.allclose(weights.sum(axis=1), 1) and weights.to_numpy().max() <= 0.3 + 1e-9 and weights.to_numpy().min() >= -1e-9
    assert (frontier["expected_return"].diff().dropna() > 0).all()
    assert (frontier["volatility"].diff().dropna() > -1e-6).all()
    assert frontier["volatility"].iloc[0] == pytest.approx(portfolio_volatility(min_variance(cov, max_weight=0.3), cov), rel=1e-4)
    assert frontier["expected_return"].iloc[-1] == pytest.approx(0.3 * (0.20 + 0.18 + 0.16) + 0.1 * 0.14)


def test_max_sharpe_sits_on_the_frontier():
    from portfolio.optimizer import efficient_frontier, ledoit_wolf_covariance
    cov = ledoit_wolf_covariance(_returns())
    mu = pd.Series(np.linspace(0.02, 0.20, 10), index=cov.columns)
    best = max_sharpe(mu, cov, risk_free_rate=0.03)
    sharpe = (best @ mu - 0.03) / portfolio_volatility(best, cov)
    assert sharpe == pytest.approx(efficient_frontier(mu, cov, 60, 0.03)["sharpe"].max(), rel=0.01)


def test_frontier_with_equal_expected_returns_collapses_to_min_variance():
    from portfolio.optimizer import efficient_frontier, ledoit_wolf_covariance
    cov = ledoit_wolf_covariance(_returns())
    frontier = efficient_frontier(pd.Series(0.1, index=cov.columns), cov, 5)
    assert np.allclose(frontier["volatility"], frontier["volatility"].iloc[0])


def test_max_sharpe_never_chases_volatility_when_nothing_beats_cash():
    """With every expected return below the risk-free rate, the naive formula would pick the riskiest stocks."""
    cov = pd.DataFrame(np.diag([0.01, 0.04, 0.25]), index=list("ABC"), columns=list("ABC"))
    for mu in (pd.Series(0.0, index=list("ABC")), pd.Series([-0.05, 0.01, 0.02], index=list("ABC"))):
        w = max_sharpe(mu, cov, risk_free_rate=0.04, max_weight=0.6)
        pd.testing.assert_series_equal(w, min_variance(cov, max_weight=0.6))
        assert w["A"] > w["B"] > w["C"]
