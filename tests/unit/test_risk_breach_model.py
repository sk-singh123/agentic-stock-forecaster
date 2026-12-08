"""Method 1: features don't leak, splits keep their gaps, and it refuses to train on too little."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from risk import breach_model as bm  # noqa: E402
from risk.features import build_features, portfolio_returns  # noqa: E402

N = 1100


def market(seed=0, n=N, k=5):
    """Stocks whose volatility rises and falls every year, so big losses cluster and are partly predictable."""
    rng = np.random.default_rng(seed)
    logvol = 0.8 * np.sin(np.arange(n) / 40)
    common = np.exp(logvol) * 0.010 * rng.normal(size=n)
    r = common[:, None] + rng.normal(0, 0.006, (n, k))
    index = pd.bdate_range("2019-01-01", periods=n)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=index, columns=[f"S{i}" for i in range(k)])
    volumes = pd.DataFrame(rng.integers(1e6, 3e6, (n, k)), index=index, columns=prices.columns)
    benchmark = pd.Series(100 * np.exp(np.cumsum(common)), index=index)
    macro = {"vix": pd.Series(20 + rng.normal(0, 1, n), index=index), "crude_oil": pd.Series(70 + rng.normal(0, 1, n), index=index)}
    return prices, volumes, benchmark, macro


WEIGHTS = {f"S{i}": 0.2 for i in range(5)}


@pytest.fixture(scope="module")
def data():
    prices, volumes, benchmark, macro = market()
    return build_features(prices, WEIGHTS, volumes, benchmark, macro)


# --- features -----------------------------------------------------------------

def test_future_data_never_changes_an_earlier_feature():
    prices, volumes, benchmark, macro = market()
    before = build_features(prices, WEIGHTS, volumes, benchmark, macro)
    cut = 800
    p, v, b = prices.copy(), volumes.copy(), benchmark.copy()
    p.iloc[cut:] *= np.linspace(1, 4, N - cut)[:, None]
    v.iloc[cut:] *= 9
    b.iloc[cut:] *= 2
    m = {k: s.where(np.arange(N) < cut, s * 5) for k, s in macro.items()}
    after = build_features(p, WEIGHTS, v, b, m)
    known = prices.index[1:cut]
    pd.testing.assert_frame_equal(before.x.loc[known], after.x.loc[known])
    assert not before.x.iloc[-1].equals(after.x.iloc[-1])


def test_features_are_the_same_whether_or_not_later_rows_exist():
    prices, volumes, benchmark, macro = market()
    full = build_features(prices, WEIGHTS, volumes, benchmark, macro)
    cut = build_features(prices.iloc[:800], WEIGHTS, volumes.iloc[:800], benchmark.iloc[:800],
                         {k: s.iloc[:800] for k, s in macro.items()})
    pd.testing.assert_frame_equal(full.x.loc[cut.x.index], cut.x)


def test_macro_values_are_lagged_a_session():
    prices, *_ = market()
    vix = pd.Series(np.arange(N, dtype=float) + 10, index=prices.index)
    x = build_features(prices, WEIGHTS, macro={"vix": vix}).x
    assert x["vix_level"].iloc[-1] == vix.iloc[-2]


def test_missing_series_are_listed_not_invented():
    prices, *_ = market()
    out = build_features(prices, WEIGHTS)
    assert {"india_vix", "vix", "usd_inr", "crude_oil", "market_beta", "volume"} == set(out.missing)
    assert not any("vix" in c or "oil" in c for c in out.x)


def test_macro_data_that_stopped_updating_is_left_out():
    prices, *_ = market()
    vix = pd.Series(20.0, index=prices.index[:-30])
    out = build_features(prices, WEIGHTS, macro={"vix": vix})
    assert "data ends on" in out.missing["vix"] and "vix_level" not in out.x


def test_a_negative_oil_price_is_skipped():
    prices, *_ = market()
    oil = pd.Series(70.0, index=prices.index)
    oil.iloc[600] = -37.0
    x = build_features(prices, WEIGHTS, macro={"crude_oil": oil}).x
    assert (x["crude_oil_change"].dropna() == 0).all()


def test_one_day_without_volume_does_not_blank_the_following_months():
    prices, volumes, *_ = market()
    volumes = volumes.astype(float)
    volumes.iloc[900] = 0
    x = build_features(prices, WEIGHTS, volumes).x
    assert x[["volume_vs_20d", "volume_20d_vs_60d"]].iloc[880:].notna().all().all()


def test_label_is_the_next_days_return(data):
    assert data.next_return.iloc[10] == data.returns.iloc[11] and np.isnan(data.next_return.iloc[-1])


def test_portfolio_returns_are_the_weighted_average():
    prices = pd.DataFrame({"A": [100, 110.0], "B": [100, 90.0]}, index=pd.bdate_range("2024-01-01", periods=2))
    assert portfolio_returns(prices, {"A": 0.75, "B": 0.25}).iloc[0] == pytest.approx(0.05)


# --- splits and refusals --------------------------------------------------------

def test_time_blocks_are_in_order_with_gaps():
    config = bm.BreachConfig(gap=7)
    train, stop, calibrate = bm.time_blocks(1000, config)
    assert stop.start - train.stop == 7 and calibrate.start - stop.stop == 7 and calibrate.stop == 1000
    with pytest.raises(bm.TooFewBreaches):
        bm.time_blocks(150, config)


def test_cross_validation_keeps_the_gap(data, monkeypatch):
    seen = []

    class Spy(bm.BreachModel):
        def fit(self, x, r):
            seen.append(x.index[-1])
            return super().fit(x, r)
    monkeypatch.setattr(bm, "BreachModel", Spy)
    folds = bm.cross_validate(data.x, data.next_return, bm.BreachConfig(loss=0.01, min_positives=10), n_splits=4)
    index = data.x.assign(r=data.next_return).dropna().index
    assert len(folds) == 4
    for last_train, fold in zip(seen, folds):
        assert index.get_loc(pd.Timestamp(fold["test_start"])) - index.get_loc(last_train) > 5


def test_walk_forward_trains_only_on_known_outcomes(data):
    """Returns after a prediction must not change it."""
    config = bm.BreachConfig(loss=0.015, min_positives=20)
    start = data.x.index[900]
    a = bm.walk_forward(data.x, data.next_return, start, config, refit_every=40)
    shocked = data.next_return.copy()
    shocked.iloc[940:] = -0.2
    b = bm.walk_forward(data.x, shocked, start, config, refit_every=40)
    early = a.index[a.index < data.x.index[940]]
    assert np.array_equal(a.loc[early, "p"], b.loc[early, "p"])


def test_refuses_to_train_on_too_few_breaches(data):
    with pytest.raises(bm.TooFewBreaches, match="needed to train"):
        bm.BreachModel(bm.BreachConfig(loss=0.15)).fit(data.x, data.next_return)
    with pytest.raises(bm.TooFewBreaches, match="never reached"):
        bm.walk_forward(data.x, data.next_return, data.x.index[900], bm.BreachConfig(loss=0.15))


# --- the model -------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["lightgbm", "sklearn"])
@pytest.mark.parametrize("calibration", ["isotonic", "platt"])
def test_learns_volatility_clustering_and_gives_probabilities(data, engine, calibration, monkeypatch):
    if engine == "lightgbm":
        pytest.importorskip("lightgbm")
    monkeypatch.setattr(bm, "backend", lambda: engine)
    from sklearn.metrics import roc_auc_score
    config = bm.BreachConfig(loss=0.015, min_positives=20, calibration=calibration)
    out = bm.walk_forward(data.x, data.next_return, data.x.index[700], config, refit_every=100)
    assert out["p"].between(0, 1, inclusive="neither").all()
    assert roc_auc_score(out["next_return"] < -0.015, out["p"]) > 0.55


def test_reproducible(data):
    config = bm.BreachConfig(loss=0.015, min_positives=20)
    rows = data.x.dropna().tail(20)
    a, b = (bm.BreachModel(config).fit(data.x, data.next_return).predict(rows) for _ in range(2))
    assert np.array_equal(a, b)


def test_multiclass_variant(data):
    config = bm.BreachConfig(loss=0.02, min_positives=10, multiclass=True)
    model = bm.BreachModel(config).fit(data.x, data.next_return)
    p = model.predict(data.x.dropna())
    assert len(model.model.classes_) > 2 and ((p > 0) & (p < 1)).all()


def test_drivers_name_real_features(data):
    model = bm.BreachModel(bm.BreachConfig(loss=0.015, min_positives=20)).fit(data.x, data.next_return)
    drivers = model.drivers(data.x.dropna().tail(1))
    assert drivers["overall"] and all(d["feature"] in data.x for d in drivers["overall"])


def test_drivers_degrade_without_shap(data, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "shap", None)
    model = bm.BreachModel(bm.BreachConfig(loss=0.015, min_positives=20)).fit(data.x, data.next_return)
    assert model.drivers(data.x.dropna().tail(1))["method"] != "shap"


def test_event_var_orders_with_alpha_and_reports_gaps(data):
    rows = data.x.dropna().tail(300)
    config = bm.BreachConfig(min_positives=15)
    ten, used = bm.threshold_var(data.x, data.next_return, rows, 0.10, config, grid=(0.0025, 0.005, 0.01, 0.015, 0.02))
    five, _ = bm.threshold_var(data.x, data.next_return, rows, 0.05, config, grid=(0.0025, 0.005, 0.01, 0.015, 0.02))
    both = np.isfinite(ten) & np.isfinite(five)
    assert len(used) >= 3 and both.any() and (five[both] >= ten[both]).all()
    never, _ = bm.threshold_var(data.x, data.next_return, rows, 1e-6, config, grid=(0.005, 0.01))
    assert np.isnan(never).all()


def test_quantile_var_is_roughly_calibrated(data):
    x = data.x.dropna()
    var = bm.quantile_var(x.iloc[:700], data.next_return, x.iloc[700:-1], 0.05, bm.BreachConfig())
    rate = np.mean(data.next_return.reindex(x.index[700:-1]).to_numpy() < -var)
    assert (var > 0).all() and 0.01 < rate < 0.12


def test_config():
    assert bm.BreachConfig.load().loss == 0.02
    with pytest.raises(ValueError, match="calibration"):
        bm.BreachConfig(calibration="vibes")
