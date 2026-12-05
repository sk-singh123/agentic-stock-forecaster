from datetime import date

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models.correlation import StockCorrelation
from database.models.financial_metric import FinancialMetric
from database.session import Base
from graph.builder import GraphBuilder


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def _add_metrics(db, symbol, net_margin, roe):
    db.add(FinancialMetric(symbol=symbol, period_end=date(2025, 12, 31), period_type="annual", metric_name="net_margin", value=net_margin))
    db.add(FinancialMetric(symbol=symbol, period_end=date(2025, 12, 31), period_type="annual", metric_name="roe", value=roe))


def _add_correlation(db, a, b, corr, window_days=90):
    symbol_a, symbol_b = sorted([a, b])
    db.add(StockCorrelation(symbol_a=symbol_a, symbol_b=symbol_b, period_end=date(2026, 7, 1), window_days=window_days, correlation=corr, observation_count=90))


def test_build_node_features_returns_one_vector_per_symbol(db_session):
    _add_metrics(db_session, "AAPL", 0.25, 0.20)
    _add_metrics(db_session, "MSFT", 0.30, 0.25)
    db_session.commit()

    builder = GraphBuilder(db_session)
    node_features = builder.build_node_features(["AAPL", "MSFT"])

    assert set(node_features.keys()) == {"AAPL", "MSFT"}
    assert len(node_features["AAPL"]) == 10  # len(NODE_FEATURE_NAMES)


def test_build_edges_filters_by_threshold_and_universe(db_session):
    _add_correlation(db_session, "AAPL", "MSFT", 0.85)
    _add_correlation(db_session, "AAPL", "GOOGL", 0.30)  # below threshold
    _add_correlation(db_session, "TSLA", "NVDA", 0.90)   # not in our universe
    db_session.commit()

    builder = GraphBuilder(db_session, correlation_threshold=0.5)
    edges = builder.build_edges(["AAPL", "MSFT", "GOOGL"])

    assert ("AAPL", "MSFT", 0.85) in edges
    assert not any(e[:2] == ("AAPL", "GOOGL") for e in edges)
    assert not any("TSLA" in e[:2] or "NVDA" in e[:2] for e in edges)


def test_build_graph_produces_symmetric_edge_index(db_session):
    _add_metrics(db_session, "AAPL", 0.25, 0.20)
    _add_metrics(db_session, "MSFT", 0.30, 0.25)
    _add_correlation(db_session, "AAPL", "MSFT", 0.8)
    db_session.commit()

    builder = GraphBuilder(db_session, correlation_threshold=0.5)
    snapshot = builder.build_graph(["AAPL", "MSFT"])

    assert snapshot.symbols == ["AAPL", "MSFT"]
    assert len(snapshot.edge_index) == 2  # one correlation pair -> 2 directed edges
    assert (0, 1) in snapshot.edge_index and (1, 0) in snapshot.edge_index
    assert all(w == pytest.approx(0.8) for w in snapshot.edge_weights)


def test_build_graph_includes_isolated_nodes_with_no_edges(db_session):
    _add_metrics(db_session, "AAPL", 0.25, 0.20)
    _add_metrics(db_session, "LONELY", 0.10, 0.05)  # no correlation data at all
    db_session.commit()

    builder = GraphBuilder(db_session, correlation_threshold=0.5)
    snapshot = builder.build_graph(["AAPL", "LONELY"])

    assert snapshot.symbols == ["AAPL", "LONELY"]
    assert snapshot.node_features.shape == (2, 10)
    assert snapshot.edge_index == []  # no edges, but both nodes still present


def test_build_graph_node_features_are_standardized(db_session):
    _add_metrics(db_session, "A", 0.10, 0.05)
    _add_metrics(db_session, "B", 0.20, 0.10)
    _add_metrics(db_session, "C", 0.30, 0.15)
    db_session.commit()

    builder = GraphBuilder(db_session)
    snapshot = builder.build_graph(["A", "B", "C"])

    net_margin_col_idx = snapshot.feature_names.index("net_margin")
    col = snapshot.node_features[:, net_margin_col_idx]
    assert col.mean() == pytest.approx(0.0, abs=1e-9)


def test_to_pyg_data_produces_correct_shapes():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")

    from graph.builder import GraphSnapshot

    snapshot = GraphSnapshot(
        symbols=["A", "B"],
        feature_names=["f1", "f2"],
        node_features=np.array([[1.0, 2.0], [3.0, 4.0]]),
        edge_index=[(0, 1), (1, 0)],
        edge_weights=[0.9, 0.9],
    )
    data = snapshot.to_pyg_data()

    assert data.x.shape == (2, 2)
    assert data.edge_index.shape == (2, 2)
    assert data.edge_attr.shape == (2,)


def test_to_pyg_data_handles_zero_edges():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")

    from graph.builder import GraphSnapshot

    snapshot = GraphSnapshot(
        symbols=["A"], feature_names=["f1"], node_features=np.array([[1.0]]),
        edge_index=[], edge_weights=[],
    )
    data = snapshot.to_pyg_data()
    assert data.edge_index.shape == (2, 0)