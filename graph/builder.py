"""
GraphBuilder: assembles a GraphSnapshot from the latest metrics/indicators
(nodes) and the correlation pairs (edges). Rebuilt fresh on every
call — nothing about graph structure is treated as persisted ground truth,
since correlations (and therefore edges) drift over time.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from correlation.engine import CorrelationEngine
from database.queries import get_latest_indicators, get_latest_metrics
from graph import features


@dataclass
class GraphSnapshot:
    """Framework-agnostic graph representation — plain numpy, no torch dependency.
    `to_pyg_data()` converts to PyTorch Geometric only when actually needed."""

    symbols: list[str]
    feature_names: list[str]
    node_features: np.ndarray  # shape (num_symbols, num_features), standardized
    edge_index: list[tuple[int, int]]  # (source_idx, target_idx), both directions per pair
    edge_weights: list[float]

    def to_pyg_data(self):
        """Lazy import: torch/torch_geometric are heavy and optional at import time —
        only required if you actually call this method."""
        import torch
        from torch_geometric.data import Data

        x = torch.tensor(self.node_features, dtype=torch.float)
        if self.edge_index:
            edge_index = torch.tensor(self.edge_index, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(self.edge_weights, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0,), dtype=torch.float)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def correlation_adjacency(returns: pd.DataFrame, window: int = 90, threshold: float | None = None,
                          top_k: int | None = None, min_overlap: int = 30) -> pd.DataFrame:
    """Symmetric weighted adjacency from the last `window` rows of `returns`; no self-loops.

    Keeps positive correlations only: those at or above `threshold`, or each stock's `top_k`
    strongest (a pair is kept if either side picks it). Uses nothing after the last row, so
    passing returns up to a forecast origin gives the graph as it was known then.
    """
    engine = CorrelationEngine(None, window_days=window, min_overlap=min_overlap)
    corr = engine.compute_correlation_matrix(returns.tail(window)).fillna(0.0).clip(lower=0.0)
    values = corr.to_numpy().copy()
    np.fill_diagonal(values, 0.0)
    keep = values > 0
    if threshold is not None:
        keep &= values >= threshold
    if top_k is not None:
        ranks = np.argsort(np.argsort(-values, axis=1, kind="stable"), axis=1, kind="stable")
        chosen = ranks < top_k
        keep &= chosen | chosen.T
    return pd.DataFrame(np.where(keep, values, 0.0), index=corr.index, columns=corr.columns)


class GraphBuilder:
    def __init__(self, db: Session, correlation_threshold: float = 0.5, correlation_window_days: int = 90):
        self.db = db
        self.correlation_threshold = correlation_threshold
        self.correlation_window_days = correlation_window_days

    def build_node_features(self, symbols: list[str]) -> dict[str, list[float]]:
        result = {}
        for symbol in symbols:
            combined = {**get_latest_metrics(self.db, symbol), **get_latest_indicators(self.db, symbol)}
            result[symbol] = features.build_feature_vector(combined)
        return result

    def build_edges(self, symbols: list[str]) -> list[tuple[str, str, float]]:
        """Correlation pairs above threshold, restricted to this symbol universe."""
        corr_engine = CorrelationEngine(self.db, window_days=self.correlation_window_days)
        pairs = corr_engine.get_correlated_pairs(threshold=self.correlation_threshold)
        symbol_set = set(symbols)
        return [(a, b, corr) for (a, b, corr) in pairs if a in symbol_set and b in symbol_set]

    def build_graph(self, symbols: list[str]) -> GraphSnapshot:
        symbol_features = self.build_node_features(symbols)
        raw_df = features.build_feature_matrix(symbol_features).loc[symbols]  # preserve caller's order
        standardized_df = features.standardize_features(raw_df)

        symbol_to_idx = {s: i for i, s in enumerate(symbols)}
        edges = self.build_edges(symbols)

        edge_index: list[tuple[int, int]] = []
        edge_weights: list[float] = []
        for a, b, corr in edges:
            i, j = symbol_to_idx[a], symbol_to_idx[b]
            edge_index.append((i, j))
            edge_weights.append(corr)
            edge_index.append((j, i))  # undirected -> both directed edges for GNN message passing
            edge_weights.append(corr)

        return GraphSnapshot(
            symbols=symbols,
            feature_names=features.NODE_FEATURE_NAMES,
            node_features=standardized_df.to_numpy(),
            edge_index=edge_index,
            edge_weights=edge_weights,
        )