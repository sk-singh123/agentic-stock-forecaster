"""
CNN-LSTM: 1-D convolutions pick out short patterns in the last 40 days of returns, volatility,
volume and RSI; an LSTM reads them in order; an LSTM decoder writes the next 20 daily returns.

Given one stock it trains on that stock alone. Given a panel it trains one network on all of them,
which is what the study does: a single stock's history is far too short for a network.
"""

from forecasting.models.neural_common import FEATURES, NeuralForecaster, decoder_module, require_torch


class CNNLSTMForecaster(NeuralForecaster):
    name = "cnn_lstm"

    def _net(self):
        torch = require_torch()
        nn, cfg, Decoder = torch.nn, self.config, decoder_module()

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Sequential(
                    nn.Conv1d(len(FEATURES), 16, 5, padding=2), nn.ReLU(), nn.Dropout(cfg.dropout),
                    nn.Conv1d(16, 16, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2))
                self.lstm = nn.LSTM(16, cfg.hidden, batch_first=True)
                self.drop = nn.Dropout(cfg.dropout)
                self.decoder = Decoder(cfg.hidden)

            def forward(self, x, adj, steps):
                b, n, w, f = x.shape
                z = self.conv(x.reshape(b * n, w, f).transpose(1, 2)).transpose(1, 2)
                _, (h, _) = self.lstm(z)
                return self.decoder(self.drop(h[-1]), steps).reshape(b, n, steps)

        return Net()
