"""
Shared data, training and interval code for the two neural return models.

Both are trained on a panel: one network, every stock's history. What keeps them honest:

- Features at day s use data up to s only. Returns are divided by that day's trailing 60-day
  volatility, so a calm utility and a volatile chip maker look alike to the network.
- The output layer starts at zero, so an untrained network IS the naive forecast. Early stopping
  can keep those initial weights, and `best_epoch == 0` in the result says when it did.
- Training labels end `embargo` sessions before the first validation forecast, so no training
  label overlaps the validation period (purged and embargoed split).
- Intervals are split-conformal: the spread of the network's own errors on the validation block.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from forecasting.models.base import (
    BaseForecaster, ForecastResult, ModelUnavailable, as_history, sample_interval,
)

HORIZONS = (1, 5, 10, 20)
MAX_H = max(HORIZONS)
FEATURES = ("return", "volatility", "volume", "rsi")
VOL_WINDOW = 60

_TRAIN_LOCK = threading.Lock()  # torch's global RNG isn't safe to seed from two threads at once
_FITTED: OrderedDict[str, dict] = OrderedDict()  # one panel fit serves every stock in the panel
_CACHE_SIZE = 64


@dataclass(frozen=True)
class NetConfig:
    window: int = 40
    hidden: int = 24
    dropout: float = 0.2
    lr: float = 2e-3
    weight_decay: float = 1e-2
    batch: int = 64            # panel dates per batch
    max_epochs: int = 25
    patience: int = 4
    val_fraction: float = 0.15
    embargo: int = 5
    stride: int = 2            # use every 2nd day as a training example; neighbours are near-duplicates
    seed: int = 7


def require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ModelUnavailable("PyTorch is not installed (pip install -r requirements.txt)") from exc
    return torch


def stock_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Causal daily features. Column `sigma` is the trailing volatility used to scale returns and forecasts."""
    from technical_indicators.formulas import rsi

    price = frame["adj_close"].astype(float)
    r = np.log(price).diff()
    sigma = r.rolling(VOL_WINDOW).std()
    out = pd.DataFrame({"r": r, "sigma": sigma}, index=frame.index)
    out["return"] = (r / sigma).clip(-6, 6)
    out["volatility"] = np.log(r.rolling(10).std() / sigma).clip(-3, 3)
    if "volume" in frame and (frame["volume"] > 0).mean() > 0.9:
        volume = frame["volume"].astype(float).where(frame["volume"] > 0)
        out["volume"] = np.log(volume / volume.rolling(20).mean()).clip(-3, 3).fillna(0.0)
    else:
        out["volume"] = 0.0
    out["rsi"] = rsi(price, 14) / 50 - 1
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def build_panel(frames: dict[str, pd.DataFrame]) -> dict:
    """Align every stock on common dates. Arrays are (dates, stocks[, features])."""
    feats = {s: stock_features(as_history(f)) for s, f in frames.items()}
    dates = None
    for f in feats.values():
        dates = f.index if dates is None else dates.intersection(f.index)
    stacked = {s: f.loc[dates] for s, f in feats.items()}
    return {"symbols": list(frames), "dates": dates,
            "x": np.stack([f[list(FEATURES)].to_numpy(np.float32) for f in stacked.values()], axis=1),
            "r": np.stack([f["r"].to_numpy(np.float32) for f in stacked.values()], axis=1),
            "sigma": np.stack([f["sigma"].to_numpy(np.float32) for f in stacked.values()], axis=1)}


def purged_split(n_dates: int, window: int, horizon: int, val_fraction: float, embargo: int):
    """(train positions, validation positions) of forecast origins inside a training panel.

    Every label ends inside the panel. The last training label ends at least `embargo` sessions
    before the first validation origin.
    """
    last = n_dates - 1 - horizon
    usable = np.arange(window - 1, last + 1)
    n_val = max(20, int(len(usable) * val_fraction))
    if len(usable) < 3 * n_val:
        raise ValueError(f"only {len(usable)} usable origins; need at least {3 * n_val} to hold out a validation block")
    val = usable[-n_val:]
    train = usable[usable + horizon + embargo < val[0]]
    if len(train) < 50:
        raise ValueError(f"only {len(train)} training origins are left after purging; need at least 50")
    return train, val


def decoder_module():
    torch = require_torch()
    nn = torch.nn

    class Decoder(nn.Module):
        """LSTM cell unrolled one session at a time; each step sees the previous step's forecast."""

        def __init__(self, hidden):
            super().__init__()
            self.cell = nn.LSTMCell(1, hidden)
            self.out = nn.Linear(hidden, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, state, steps):
            h, c, y, outputs = state, torch.zeros_like(state), state.new_zeros(len(state), 1), []
            for _ in range(steps):
                h, c = self.cell(y, (h, c))
                y = self.out(h)
                outputs.append(y)
            return torch.cat(outputs, dim=1)

    return Decoder


class NeuralForecaster(BaseForecaster):
    target = "return"
    min_history = 400
    min_stocks = 1

    def __init__(self, seed: int = 7, **config):
        super().__init__(seed)
        self.config = NetConfig(seed=seed, **config)

    # --- what each model defines ---

    def _net(self):
        """Module mapping (batch, stocks, window, features) and (batch, stocks, stocks) to
        (batch, stocks, steps) daily returns in units of each stock's trailing volatility."""
        raise NotImplementedError

    def _graphs(self, panel) -> np.ndarray | None:
        """(dates, stocks, stocks) adjacency, each using only data up to that date. None = no graph."""
        return None

    # --- fitting ---

    def _fit(self, history, panel: dict[str, pd.DataFrame] | None = None, symbol: str | None = None, **kwargs):
        frames = {s: as_history(f).loc[:history.index[-1]] for s, f in (panel or {}).items()}
        self._symbol = symbol or "_"
        frames[self._symbol] = history
        self.fit_panel(frames)

    def fit_panel(self, frames: dict[str, pd.DataFrame]) -> "NeuralForecaster":
        """Train one network on every stock in `frames`. Use predict_all() afterwards."""
        require_torch()
        if len(frames) < self.min_stocks:
            raise ModelUnavailable(f"{self.name} needs at least {self.min_stocks} stocks, got {len(frames)}")
        frames = dict(sorted(frames.items()))
        self._last_prices = {s: float(as_history(f)["adj_close"].iloc[-1]) for s, f in frames.items()}
        panel = build_panel(frames)
        key = hashlib.sha256(repr((self.name, asdict(self.config), panel["symbols"], str(panel["dates"][-1:]))).encode()
                             + panel["x"].tobytes()).hexdigest()
        with _TRAIN_LOCK:
            if key not in _FITTED:
                _FITTED[key] = self._train(panel)
                while len(_FITTED) > _CACHE_SIZE:
                    _FITTED.popitem(last=False)
            self._state = _FITTED[key]
        return self

    def _train(self, panel) -> dict:
        import torch
        cfg = self.config
        x, r, sigma = (torch.from_numpy(panel[k]) for k in ("x", "r", "sigma"))
        n_dates = len(x)
        graphs = self._graphs(panel)
        adj = torch.from_numpy(graphs.astype(np.float32)) if graphs is not None else None
        train, val = purged_split(n_dates, cfg.window, MAX_H, cfg.val_fraction, cfg.embargo)
        train = train[::-1][::cfg.stride][::-1]

        cumulative = torch.cumsum(r, dim=0)
        root_h = torch.sqrt(torch.arange(1, MAX_H + 1, dtype=torch.float32))

        def inputs(origins):
            idx = torch.as_tensor(origins.copy())
            offsets = torch.arange(-cfg.window + 1, 1)
            return (x[idx[:, None] + offsets].permute(0, 2, 1, 3),       # batch, stocks, window, features
                    adj[idx] if adj is not None else None)

        def labels(origins):
            idx = torch.as_tensor(origins.copy())
            steps = torch.arange(1, MAX_H + 1)
            moves = cumulative[idx[:, None] + steps] - cumulative[idx][:, None]  # batch, steps, stocks
            return moves.permute(0, 2, 1) / (sigma[idx][:, :, None] * root_h)    # standardized cumulative returns

        def forward(net, origins):
            return torch.cumsum(net(*inputs(origins), MAX_H), dim=-1) / root_h

        picks = torch.tensor([h - 1 for h in HORIZONS])
        loss_fn = torch.nn.SmoothL1Loss()

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            rng = np.random.default_rng(cfg.seed)
            net = self._net()
            optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
            val_labels = labels(val)

            def validate():
                net.eval()
                with torch.no_grad():
                    out = torch.cat([forward(net, chunk) for chunk in np.array_split(val, max(1, len(val) // 128))])
                return out, float(loss_fn(out[..., picks], val_labels[..., picks]))

            out, best = validate()
            naive_loss, best_epoch, best_out = best, 0, out
            weights = {k: v.clone() for k, v in net.state_dict().items()}
            for epoch in range(1, cfg.max_epochs + 1):
                net.train()
                order = rng.permutation(train)
                for start in range(0, len(order), cfg.batch):
                    batch = order[start:start + cfg.batch]
                    loss = loss_fn(forward(net, batch)[..., picks], labels(batch)[..., picks])
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    optimizer.step()
                out, score = validate()
                if score < best - 1e-5:
                    best, best_epoch, best_out = score, epoch, out
                    weights = {k: v.clone() for k, v in net.state_dict().items()}
                elif epoch - best_epoch >= cfg.patience:
                    break
            net.load_state_dict(weights)
            net.eval()
            with torch.no_grad():
                steps = net(*inputs(np.array([n_dates - 1])), 3 * MAX_H + 3)[0]  # 63 sessions, the app's maximum

        residuals = (val_labels - best_out).reshape(-1, MAX_H).numpy()  # standardized, one row per (date, stock)
        return {"symbols": panel["symbols"], "cumulative": torch.cumsum(steps, dim=-1).numpy().astype(float),
                "sigma": panel["sigma"][-1].astype(float), "residuals": residuals.astype(float),
                "params": {"best_epoch": best_epoch, "epochs_run": epoch, "val_loss": round(best, 5),
                           "naive_val_loss": round(naive_loss, 5), "train_origins": len(train), "val_origins": len(val),
                           "train_label_end": str(panel["dates"][train[-1] + MAX_H])[:10],
                           "val_start": str(panel["dates"][val[0]])[:10],
                           "stocks": len(panel["symbols"]), "weights": sum(p.numel() for p in net.parameters())}}

    # --- forecasting ---

    def _result(self, symbol: str, horizon: int, n_paths: int | None) -> ForecastResult:
        state = self._state
        i = state["symbols"].index(symbol)
        if horizon > state["cumulative"].shape[1]:
            raise ValueError(f"{self.name} forecasts at most {state['cumulative'].shape[1]} sessions ahead")
        sigma = state["sigma"][i]
        point = state["cumulative"][i, :horizon] * sigma
        residuals = state["residuals"]
        wanted = min(n_paths or 1000, len(residuals))
        residuals = residuals[np.linspace(0, len(residuals) - 1, wanted).astype(int)]
        if horizon > MAX_H:  # past the trained range, reuse the 20-session error shape and let it grow with sqrt(h)
            residuals = np.concatenate([residuals, np.repeat(residuals[:, -1:], horizon - MAX_H, axis=1)], axis=1)
        samples = point + residuals[:, :horizon] * sigma * np.sqrt(np.arange(1, horizon + 1))
        lower, upper = sample_interval(samples)
        lower = {k: np.minimum(v, point) for k, v in lower.items()}
        upper = {k: np.maximum(v, point) for k, v in upper.items()}
        params = dict(state["params"], extrapolated=horizon > MAX_H)
        return ForecastResult(self.name, self.target, point, lower, upper, samples=samples, params=params,
                              last_price=self._last_prices[symbol], fit_seconds=self.fit_seconds)

    def _predict(self, horizon, n_paths=None):
        return self._result(self._symbol, horizon, n_paths)

    def predict_all(self, horizon: int, n_paths: int | None = None) -> dict[str, ForecastResult]:
        return {s: self._result(s, horizon, n_paths) for s in self._state["symbols"]}
