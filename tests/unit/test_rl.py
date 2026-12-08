"""RL environment accounting and no-look-ahead checks, plus a smoke test of each agent."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")

from rl.env import LOOKBACK, TEMPLATES, PortfolioEnv, template_weights  # noqa: E402


def make_prices(n=500, k=4, seed=0):
    r = np.random.default_rng(seed).normal(0.0004, 0.012, (n, k))
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=pd.bdate_range("2020-01-01", periods=n),
                        columns=[f"S{i}" for i in range(k)])


PRICES = make_prices()
PERIOD = (PRICES.index[300], PRICES.index[-1])


def env(**kwargs):
    e = PortfolioEnv(PRICES, *PERIOD, **kwargs)
    e.reset(seed=0)
    return e


def test_passes_the_gymnasium_checker():
    from gymnasium.utils.env_checker import check_env
    for discrete in (False, True):
        check_env(PortfolioEnv(PRICES, *PERIOD, discrete=discrete, episode_steps=10), skip_render_check=True)


def test_weights_are_long_only_capped_and_sum_to_one():
    e = env(max_weight=0.3)
    for seed in range(20):
        w = e.target_weights(np.random.default_rng(seed).uniform(-1, 1, 5))
        assert w.sum() == pytest.approx(1) and (w >= 0).all() and w[:4].max() <= 0.3 + 1e-12


def test_all_cash_earns_the_risk_free_rate_and_zero_excess():
    e = env(discrete=True, risk_free=0.05)
    _, reward, _, _, info = e.step(TEMPLATES.index("cash"))
    assert info["net_return"] == pytest.approx((1 + 0.05 / 252) ** 5 - 1)
    assert reward == pytest.approx(0, abs=1e-9) and info["turnover"] == 0


def test_trades_one_session_after_the_decision_and_pays_costs():
    e = env(discrete=True, cost_bps=15, max_weight=1.0)
    t = e.t
    _, _, _, _, info = e.step(TEMPLATES.index("equal_weight"))
    held = PRICES.iloc[t + 1 + 5] / PRICES.iloc[t + 1]          # bought at the close of t+1, not t
    assert info["net_return"] == pytest.approx((1 - 0.0015) * held.mean() - 1)
    assert info["turnover"] == pytest.approx(0.5)


def test_holding_drifted_weights_costs_nothing():
    e = env(discrete=True, max_weight=1.0)
    e.step(TEMPLATES.index("equal_weight"))
    drifted = e.weights.copy()
    e.target_weights = lambda action: drifted
    assert e.step(0)[4]["turnover"] == pytest.approx(0)


def test_decisions_never_depend_on_later_prices():
    changed = PRICES.copy()
    changed.iloc[400:] *= np.linspace(1, 3, 100)[:, None]
    a, b = PortfolioEnv(PRICES, *PERIOD), PortfolioEnv(changed, *PERIOD)
    assert np.array_equal(a.market_state[:400], b.market_state[:400])
    assert np.allclose(template_weights(PRICES.iloc[:400], 0.4), template_weights(changed.iloc[:400], 0.4))


def test_evaluation_covers_the_period_without_gaps():
    e = env()
    dates, done = [], False
    while not done:
        _, _, done, _, info = e.step(np.zeros(5))
        dates.append(PRICES.index.get_loc(info["date"]))
    assert dates[0] == 300 and set(np.diff(dates)) == {5}
    assert dates[-1] + 1 + 5 <= len(PRICES) - 1 < dates[-1] + 1 + 10


def test_turnover_penalty_lowers_reward():
    cheap = env(discrete=True, turnover_penalty=0.0).step(1)[1]
    dear = env(discrete=True, turnover_penalty=0.01).step(1)[1]
    assert dear < cheap


def test_templates():
    w = template_weights(PRICES, cap=0.4)
    assert w.shape == (5, 4) and np.allclose(w[1:].sum(axis=1), 1) and (w >= 0).all() and w[0].sum() == 0
    assert (w[4] > 0).sum() == 1


def test_bad_inputs():
    with pytest.raises(ValueError, match="complete"):
        PortfolioEnv(PRICES.where(PRICES > 101), *PERIOD)
    with pytest.raises(ValueError, match="no room"):
        PortfolioEnv(PRICES, PRICES.index[-3], PRICES.index[-1])
    assert PortfolioEnv(PRICES, PRICES.index[0], PRICES.index[-1]).first == LOOKBACK


@pytest.mark.parametrize("algorithm", ["ppo", "dqn"])
def test_agent_trains_runs_and_reproduces(algorithm):
    pytest.importorskip("stable_baselines3")
    from rl.agents import RLConfig, run_policy, train
    prices = make_prices(700)
    periods = [(prices.index[260], prices.index[450]), (prices.index[451], prices.index[560])]
    test = (prices.index[561], prices.index[-1])
    runs = []
    for _ in range(2):
        model = train(algorithm, prices, *periods, seed=3, config=RLConfig(timesteps=1200, eval_every=600, episode_steps=20))
        runs.append(run_policy(model, prices, test, discrete=algorithm == "dqn"))
    assert list(runs[0]) == list(runs[1]) and min(runs[0]) == test[0]
    assert all(np.allclose(runs[0][d], runs[1][d]) for d in runs[0])
    assert all(w.sum() == pytest.approx(1) for w in runs[0].values())


def test_training_never_sees_the_test_period():
    pytest.importorskip("stable_baselines3")
    from rl.agents import RLConfig, run_policy, train
    prices = make_prices(700)
    periods = [(prices.index[260], prices.index[450]), (prices.index[451], prices.index[560])]
    changed = prices.copy()
    changed.iloc[561:] *= 5
    cfg = RLConfig(timesteps=1100, eval_every=520, episode_steps=20)
    window = (prices.index[480], prices.index[550])
    a, b = (run_policy(train("ppo", p, *periods, config=cfg), prices, window, False) for p in (prices, changed))
    assert all(np.allclose(a[d], b[d]) for d in a)


def test_unknown_algorithm():
    pytest.importorskip("stable_baselines3")
    from rl.agents import train
    with pytest.raises(ValueError, match="algorithm"):
        train("a2c", PRICES, PERIOD, PERIOD)


def test_tuned_settings_are_valid_for_the_agents():
    from forecasting import registry
    from rl.agents import RLConfig
    for name in ("ppo", "dqn"):
        assert registry.tuned(name) and RLConfig(**registry.tuned(name))
