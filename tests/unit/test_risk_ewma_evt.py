"""Method 2: EWMA recursion, GPD tail, VaR and ES. Known answers, properties, and no look-ahead."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from risk import ewma_evt_var as ev

CONFIG = ev.VaRConfig()


def series(values, start="2015-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)))


def test_ewma_matches_a_hand_computed_series():
    r = np.r_[np.tile([0.01, -0.01], 15), 0.03, -0.02]
    sigma = ev.ewma_sigma(r, decay=0.9)
    seed = 30 * 0.01 ** 2 / 29                     # sample variance of fifteen +1% and fifteen -1%
    first = 0.9 * seed + 0.1 * 0.03 ** 2
    second = 0.9 * first + 0.1 * 0.02 ** 2
    assert np.isnan(sigma[:30]).all() and len(sigma) == len(r) + 1
    assert sigma[30:] ** 2 == pytest.approx([seed, first, second])


def test_ewma_for_day_t_ignores_day_t_and_later():
    r = np.random.default_rng(0).normal(0, 0.01, 200)
    changed = r.copy()
    changed[120:] *= 10
    a, b = ev.ewma_sigma(r), ev.ewma_sigma(changed)
    assert np.array_equal(a[:121], b[:121], equal_nan=True) and a[121] != b[121]


def test_normal_returns_give_the_normal_quantile():
    r = np.random.default_rng(1).normal(0, 0.01, 20_000)
    config = ev.VaRConfig(decay=0.999, window=20_000)
    sigma = ev.ewma_sigma(r, config.decay)
    for method, tolerance in (("ewma_normal", 0.03), ("historical", 0.05), ("fhs", 0.05), ("fhs_evt", 0.05)):
        out = ev.estimate(r, sigma, method, config)
        for alpha in (0.05, 0.01):
            assert out[alpha]["var"] == pytest.approx(0.01 * stats.norm.ppf(1 - alpha), rel=tolerance), method
    assert ev.estimate(r, sigma, "fhs_evt", config)[0.001]["var"] == pytest.approx(0.01 * stats.norm.ppf(0.999), rel=0.08)


@pytest.mark.parametrize("xi,beta", [(0.3, 0.6), (0.05, 1.0), (-0.1, 0.8)])
def test_gpd_fit_recovers_known_parameters(xi, beta):
    rng = np.random.default_rng(2)
    tail = 2.0 + stats.genpareto.rvs(xi, scale=beta, size=5_000, random_state=rng)
    losses = np.r_[rng.uniform(-2, 2.0, 95_000), tail]
    fit = ev.fit_tail(losses, 0.95)
    assert not fit.fallback and fit.xi == pytest.approx(xi, abs=0.06) and fit.beta == pytest.approx(beta, rel=0.08)
    # 99.9% of all losses is the 98th percentile of the tail.
    truth = 2.0 + stats.genpareto.ppf(0.98, xi, scale=beta)
    assert fit.quantile(0.999) == pytest.approx(truth, rel=0.05)


def test_es_formula_matches_monte_carlo():
    fit = ev.TailFit(xi=0.2, beta=0.7, u=1.6, n=1000, n_exceedances=50)
    q, es = fit.quantile_and_es(0.99)
    draws = 1.6 + stats.genpareto.rvs(0.2, scale=0.7, size=2_000_000, random_state=np.random.default_rng(3))
    assert q == pytest.approx(np.quantile(draws, 0.8), rel=0.01)   # 1% overall is the worst fifth of the 5% tail
    assert es == pytest.approx(draws[draws > q].mean(), rel=0.01)


def test_zero_xi_uses_the_exponential_limit():
    near, zero = ev.TailFit(1e-4, 0.7, 1.6, 1000, 50), ev.TailFit(0.0, 0.7, 1.6, 1000, 50)
    assert zero.quantile(0.999) == pytest.approx(1.6 + 0.7 * np.log(50))
    assert zero.quantile(0.999) == pytest.approx(near.quantile(0.999), rel=1e-3)


def test_fallback_on_too_few_exceedances_uses_the_empirical_quantile():
    losses = np.random.default_rng(4).normal(size=400)
    fit = ev.fit_tail(losses, 0.95, min_exceedances=30)
    assert fit.fallback and fit.n_exceedances == 20 and "20 tail observations" in fit.reason
    assert fit.quantile(0.99) == pytest.approx(np.quantile(losses, 0.99))


def test_fallback_on_an_infinite_mean_tail_and_on_a_crash(monkeypatch):
    losses = np.random.default_rng(5).normal(size=2000)
    monkeypatch.setattr(ev.stats.genpareto, "fit", lambda *a, **k: (1.3, 0, 0.5))
    assert "too heavy" in ev.fit_tail(losses).reason

    def crash(*a, **k):
        raise RuntimeError
    monkeypatch.setattr(ev.stats.genpareto, "fit", crash)
    fit = ev.fit_tail(losses)
    assert fit.fallback and "failed" in fit.reason and np.isfinite(fit.quantile(0.999))


@pytest.mark.parametrize("seed", range(4))
def test_es_is_never_below_var(seed):
    r = stats.t.rvs(4, size=1200, random_state=np.random.default_rng(seed)) * 0.008
    report = ev.current_var(series(r))
    assert set(report["estimates"]) == set(ev.METHODS) and report["failed"] == {}
    for levels in report["estimates"].values():
        assert all(e["es"] >= e["var"] for e in levels.values())
        assert levels["0.05"]["var"] < levels["0.01"]["var"] < levels["0.001"]["var"]


def test_rolling_var_never_uses_the_day_it_forecasts_or_later():
    r = series(np.random.default_rng(6).normal(0, 0.01, 500))
    changed = r.copy()
    changed.iloc[400:] *= 8
    a, b = ev.rolling_var(r), ev.rolling_var(changed)
    columns = [c for c in a if c != "return"]
    pd.testing.assert_frame_equal(a.loc[:r.index[400], columns], b.loc[:r.index[400], columns])
    assert a["sigma"].iloc[-1] != b["sigma"].iloc[-1]


def test_rolling_var_has_about_the_right_breach_rate_under_changing_volatility():
    rng = np.random.default_rng(7)
    sigma = 0.01 * np.exp(0.6 * np.sin(np.arange(3000) / 60))
    r = series(sigma * rng.normal(size=3000))
    rolling = ev.rolling_var(r, methods=("historical", "fhs_evt"))
    rate = {m: (rolling["return"] < -rolling[f"var_{m}_0.01"]).mean() for m in ("historical", "fhs_evt")}
    assert 0.005 < rate["fhs_evt"] < 0.016


def test_garch_sigma_layout_and_causality():
    r = np.random.default_rng(8).normal(0, 0.01, 400)
    changed = r.copy()
    changed[350:] *= 5
    a, b = ev.garch_sigma(r), ev.garch_sigma(changed)
    assert len(a) == 401 and np.array_equal(a[:351], b[:351], equal_nan=True) and a[-1] < b[-1]


def test_exceptions_table():
    rolling = pd.DataFrame({"return": [-0.05, 0.01], "var_fhs_evt_0.01": [0.03, 0.03]})
    assert ev.exceptions_table(rolling)["breach"].tolist() == [True, False]


def test_filtered_scenarios_are_rescaled_to_todays_volatility():
    rng = np.random.default_rng(9)
    calm_then_wild = np.r_[rng.normal(0, 0.005, 800), rng.normal(0, 0.03, 200)]
    out = ev.filtered_scenarios(pd.DataFrame({"A": calm_then_wild, "B": rng.normal(0, 0.01, 1000)}))
    assert out.shape == (970, 2)
    assert out[:, 0].std() > 2 * calm_then_wild.std() * 0.6 and out[:, 1].std() == pytest.approx(0.01, rel=0.4)


def test_bad_inputs():
    with pytest.raises(ValueError, match="at least 250"):
        ev.current_var(series(np.zeros(100)))
    with pytest.raises(ValueError, match="missing"):
        ev.rolling_var(series(np.r_[np.nan, np.zeros(400)]))
    with pytest.raises(ValueError):
        ev.VaRConfig(decay=1.2)


def test_config_file_loads():
    assert ev.VaRConfig.load() == ev.VaRConfig()


# --- CVaR optimizer -----------------------------------------------------------

def test_min_cvar_beats_equal_weight_and_min_variance_on_its_own_measure():
    from portfolio.optimizer import min_cvar, min_variance
    rng = np.random.default_rng(10)
    # B is as volatile as A overall but crashes: variance can't tell, CVaR can.
    a = rng.normal(0, 0.01, 2000)
    b = np.where(rng.random(2000) < 0.03, -0.05, rng.normal(0.0015, 0.005, 2000))
    c = rng.normal(0, 0.012, 2000)
    scenarios = np.column_stack([a, b, c])
    cov = pd.DataFrame(np.cov(scenarios.T), index=list("ABC"), columns=list("ABC"))

    def cvar(w):
        loss = np.sort(-scenarios @ np.asarray(w))[::-1]
        return loss[:100].mean()

    best = min_cvar(scenarios, list("ABC"), 0.05)
    assert best.sum() == pytest.approx(1) and (best >= 0).all()
    assert cvar(best) <= cvar(min_variance(cov)) and cvar(best) < cvar([1 / 3] * 3)


def test_cvar_constraint_binds():
    from portfolio.optimizer import min_cvar
    rng = np.random.default_rng(11)
    scenarios = rng.normal(0, [0.005, 0.03], (1500, 2))
    mu = pd.Series({"SAFE": 0.02, "RISKY": 0.20})
    w = min_cvar(scenarios, ["SAFE", "RISKY"], 0.05, expected_returns=mu, cvar_limit=0.02)
    loss = np.sort(-scenarios @ w.to_numpy())[::-1]
    assert loss[:75].mean() == pytest.approx(0.02, rel=0.01) and 0 < w["RISKY"] < 1
    with pytest.raises(RuntimeError, match="failed"):
        min_cvar(scenarios, ["SAFE", "RISKY"], 0.05, expected_returns=mu, cvar_limit=0.001)
    with pytest.raises(ValueError, match="together"):
        min_cvar(scenarios, ["SAFE", "RISKY"], cvar_limit=0.01)
    with pytest.raises(ValueError, match="too few"):
        min_cvar(scenarios[:50], ["SAFE", "RISKY"], 0.05)


def test_min_cvar_respects_the_cap():
    from portfolio.optimizer import min_cvar
    w = min_cvar(np.random.default_rng(12).normal(0, [0.001, 0.02, 0.02, 0.02], (500, 4)), list("ABCD"), max_weight=0.3)
    assert w.max() <= 0.3 + 1e-9
