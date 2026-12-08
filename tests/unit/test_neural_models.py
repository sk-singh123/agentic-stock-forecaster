"""CNN-LSTM and GNN-LSTM: no look-ahead, honest defaults, and they can learn when there is something to learn."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from forecasting.models import neural_common as nc  # noqa: E402
from forecasting.models.base import ModelUnavailable  # noqa: E402
from forecasting.models.cnn_lstm_model import CNNLSTMForecaster  # noqa: E402
from forecasting.models.gnn_lstm_model import GNNLSTMForecaster, dense_gcn_module  # noqa: E402

FAST = {"max_epochs": 2, "patience": 1, "stride": 4}
MODELS = [CNNLSTMForecaster, GNNLSTMForecaster]


def panel(n=600, stocks=4, seed=0):
    rng = np.random.default_rng(seed)
    market = rng.normal(0, 0.008, n)
    index = pd.bdate_range("2020-01-01", periods=n)
    return {f"S{i}": pd.DataFrame({"adj_close": 100 * np.exp(np.cumsum(market + rng.normal(0, 0.01, n))),
                                   "volume": rng.integers(1e6, 2e6, n)}, index=index) for i in range(stocks)}


@pytest.fixture(autouse=True)
def clear_cache():
    nc._FITTED.clear()


@pytest.mark.parametrize("cls", MODELS)
def test_interface_and_reproducibility(cls):
    frames = panel()
    results = []
    for _ in range(2):
        nc._FITTED.clear()
        results.append(cls(**FAST).fit_panel(frames).predict_all(20))
    for symbol in frames:
        a, b = results[0][symbol], results[1][symbol]
        assert a.target == "return" and a.point.shape == (20,)
        assert np.array_equal(a.point, b.point)
        assert (a.lower[95] <= a.lower[80]).all() and (a.lower[80] <= a.point).all() and (a.point <= a.upper[80]).all()
        assert a.last_price == pytest.approx(frames[symbol]["adj_close"].iloc[-1])
        assert a.samples.shape[1] == 20


@pytest.mark.parametrize("cls", MODELS)
def test_single_stock_entry_point_matches_the_panel(cls):
    frames = panel()
    one = cls(**FAST).fit(frames["S1"], panel=frames, symbol="S1").predict(10)
    everyone = cls(**FAST).fit_panel(frames).predict_all(10)["S1"]
    assert np.allclose(one.point, everyone.point)


@pytest.mark.parametrize("cls", MODELS)
def test_panel_rows_after_the_forecast_date_are_ignored(cls):
    """The caller may hold newer prices for the other stocks; they must not leak into the forecast."""
    frames = panel(700)
    cut = {s: f.iloc[:600] for s, f in frames.items()}
    clean = cls(**FAST).fit(cut["S0"], panel=cut, symbol="S0").predict(10)
    nc._FITTED.clear()
    leaky = cls(**FAST).fit(cut["S0"], panel=frames, symbol="S0").predict(10)
    assert np.array_equal(clean.point, leaky.point)


def test_features_are_causal():
    frame = panel(300)["S0"]
    full = nc.stock_features(frame)
    cut = nc.stock_features(frame.iloc[:200])
    pd.testing.assert_frame_equal(full.loc[cut.index], cut)


def test_split_is_purged_and_embargoed():
    train, val = nc.purged_split(1000, window=40, horizon=20, val_fraction=0.15, embargo=5)
    assert train[-1] + 20 + 5 < val[0]      # last training label, plus the embargo, ends before validation starts
    assert val[-1] + 20 == 999              # validation labels stay inside the panel
    with pytest.raises(ValueError, match="usable origins"):
        nc.purged_split(100, 40, 20, 0.15, 5)


@pytest.mark.parametrize("cls", MODELS)
def test_untrained_network_is_the_naive_forecast(cls):
    net = cls()._net()
    with torch.no_grad():
        out = net(torch.randn(2, 4, 40, 4), torch.rand(2, 4, 4), 20)
    assert out.shape == (2, 4, 20) and torch.all(out == 0)


def test_cnn_lstm_learns_a_pattern_that_is_there():
    """Returns with strong momentum: the network must beat naive on validation. Guards against a model that can't learn."""
    rng = np.random.default_rng(5)
    frames = {}
    for i in range(3):
        r = np.zeros(900)
        for t in range(1, 900):
            r[t] = 0.6 * r[t - 1] + rng.normal(0, 0.01)
        frames[f"S{i}"] = pd.DataFrame({"adj_close": 100 * np.exp(np.cumsum(r))}, index=pd.bdate_range("2019-01-01", periods=900))
    params = CNNLSTMForecaster(max_epochs=12).fit_panel(frames).predict_all(5)["S0"].params
    assert params["best_epoch"] > 0 and params["val_loss"] < 0.97 * params["naive_val_loss"]


def test_horizon_limits():
    model = CNNLSTMForecaster(**FAST).fit_panel(panel())
    assert model.predict_all(63)["S0"].params["extrapolated"]
    assert not model.predict_all(20)["S0"].params["extrapolated"]
    with pytest.raises(ValueError, match="at most"):
        model.predict_all(64)


def test_gnn_needs_a_panel():
    with pytest.raises(ModelUnavailable, match="at least 3 stocks"):
        GNNLSTMForecaster(**FAST).fit(panel()["S0"])


def test_gnn_graph_never_sees_the_future():
    built = nc.build_panel(panel(500))
    full = GNNLSTMForecaster()._graphs(built)
    changed = {**built, "r": built["r"].copy()}
    changed["r"][-30:] = np.random.default_rng(9).normal(0, 0.05, changed["r"][-30:].shape)
    other = GNNLSTMForecaster()._graphs(changed)
    assert np.array_equal(full[:-30], other[:-30])
    assert not np.array_equal(full[-1], other[-1])


def test_gnn_output_depends_on_neighbours():
    torch.manual_seed(0)
    net = GNNLSTMForecaster()._net().eval()
    torch.nn.init.normal_(net.decoder.out.weight)
    x = torch.randn(1, 4, 40, 4)
    linked = torch.ones(1, 4, 4) - torch.eye(4)
    with torch.no_grad():
        assert not torch.allclose(net(x, linked, 5), net(x, torch.zeros(1, 4, 4), 5))


def test_fallback_gcn_matches_torch_geometric():
    pytest.importorskip("torch_geometric")
    pyg, own = dense_gcn_module()(6, 3), dense_gcn_module(prefer_pyg=False)(6, 3)
    own.load_state_dict({"lin.weight": pyg.lin.weight, "bias": pyg.bias})
    x, adj = torch.randn(2, 5, 6), (torch.rand(2, 5, 5) > 0.5).float()
    adj = ((adj + adj.transpose(1, 2)) > 0).float()
    assert torch.allclose(pyg(x, adj), own(x, adj), atol=1e-6)


def test_correlation_adjacency():
    from graph.builder import correlation_adjacency
    r = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 5)), columns=list("ABCDE"))
    r["B"] = r["A"] + 0.1 * r["B"]
    r["C"] = -r["A"]
    adj = correlation_adjacency(r, window=90, top_k=2)
    assert np.allclose(adj, adj.T) and np.all(np.diag(adj) == 0) and (adj.to_numpy() >= 0).all()
    assert adj.loc["A", "B"] > 0.9 and adj.loc["A", "C"] == 0  # negative correlation is not an edge
    assert (correlation_adjacency(r, threshold=0.9) > 0).sum().sum() == 2
