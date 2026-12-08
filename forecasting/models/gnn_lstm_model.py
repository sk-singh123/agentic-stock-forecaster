"""
GNN-LSTM: each stock's last 40 days go through a shared LSTM; a graph convolution mixes every
stock's summary with those of the stocks it is correlated with; an LSTM decoder writes the next
20 daily returns. One network for the whole panel.

The graph is the project's rolling correlation graph (graph.builder.correlation_adjacency). For an
example dated s it's built from the 90 sessions ending at or before s, refreshed every 21 sessions,
so neither training nor forecasting ever sees a future correlation.
"""

import numpy as np
import pandas as pd

from forecasting.models.neural_common import FEATURES, NeuralForecaster, decoder_module, require_torch

GRAPH_WINDOW = 90
GRAPH_REFRESH = 21
TOP_K = 4


def dense_gcn_module(prefer_pyg: bool = True):
    """torch_geometric's DenseGCNConv if installed, else the same layer in plain torch."""
    torch = require_torch()
    if prefer_pyg:
        try:
            from torch_geometric.nn import DenseGCNConv
            return DenseGCNConv
        except ImportError:
            pass

    class DenseGCN(torch.nn.Module):
        def __init__(self, inputs, outputs):
            super().__init__()
            self.lin = torch.nn.Linear(inputs, outputs, bias=False)
            self.bias = torch.nn.Parameter(torch.zeros(outputs))
            torch.nn.init.xavier_uniform_(self.lin.weight)

        def forward(self, x, adj):
            adj = adj.clone()
            idx = torch.arange(adj.size(-1))
            adj[:, idx, idx] = 1
            inv_sqrt = adj.sum(-1).clamp(min=1).pow(-0.5)
            return (inv_sqrt.unsqueeze(-1) * adj * inv_sqrt.unsqueeze(-2)) @ self.lin(x) + self.bias

    return DenseGCN


class GNNLSTMForecaster(NeuralForecaster):
    name = "gnn_lstm"
    min_stocks = 3

    def _graphs(self, panel):
        from graph.builder import correlation_adjacency

        r = pd.DataFrame(panel["r"], index=panel["dates"], columns=panel["symbols"])
        n = len(panel["symbols"])
        out = np.zeros((len(r), n, n))
        # Count refresh dates back from the last day, so the forecast itself uses a graph built today.
        for end in range(len(r) - 1, GRAPH_WINDOW - 1, -GRAPH_REFRESH):
            adjacency = correlation_adjacency(r.iloc[:end + 1], window=GRAPH_WINDOW, top_k=min(TOP_K, n - 1))
            out[end:end + GRAPH_REFRESH] = adjacency.to_numpy()
        return out

    def _net(self):
        torch = require_torch()
        nn, cfg, Decoder, GCN = torch.nn, self.config, decoder_module(), dense_gcn_module()

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.LSTM(len(FEATURES), cfg.hidden, batch_first=True)
                self.gcn = GCN(cfg.hidden, cfg.hidden)
                self.mix = nn.Linear(2 * cfg.hidden, cfg.hidden)
                self.drop = nn.Dropout(cfg.dropout)
                self.decoder = Decoder(cfg.hidden)

            def forward(self, x, adj, steps):
                b, n, w, f = x.shape
                _, (h, _) = self.encoder(x.reshape(b * n, w, f))
                own = h[-1].reshape(b, n, -1)
                neighbours = torch.relu(self.gcn(own, adj))
                state = torch.tanh(self.mix(self.drop(torch.cat([own, neighbours], dim=-1))))
                return self.decoder(state.reshape(b * n, -1), steps).reshape(b, n, steps)

        return Net()
