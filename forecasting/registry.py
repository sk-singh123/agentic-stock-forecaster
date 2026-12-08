"""Model name -> class, plus which models config/models.toml enables and which can run here."""

from __future__ import annotations

import importlib.util
import tomllib
from functools import lru_cache
from importlib import import_module
from pathlib import Path

from forecasting.models.base import BaseForecaster, ModelUnavailable

CONFIG = Path(__file__).resolve().parents[1] / "config/models.toml"

# Strings, not imports, so torch and arch load only when a model that needs them is used.
_CLASSES = {
    "naive": "naive:NaiveForecaster",
    "arima": "arima_model:ARIMAForecaster",
    "cnn_lstm": "cnn_lstm_model:CNNLSTMForecaster",
    "gnn_lstm": "gnn_lstm_model:GNNLSTMForecaster",
    "rolling_std": "arch_garch_model:RollingStdForecaster",
    "ewma": "arch_garch_model:EWMAForecaster",
    "arch": "arch_garch_model:ARCHForecaster",
    "garch": "arch_garch_model:GARCHForecaster",
    "egarch": "arch_garch_model:EGARCHForecaster",
    "gjr_garch": "arch_garch_model:GJRGARCHForecaster",
    "mc_gbm": "monte_carlo_model:GBMForecaster",
    "mc_gbm_garch": "monte_carlo_model:GBMGarchForecaster",
    "mc_bootstrap": "monte_carlo_model:BootstrapForecaster",
}
TARGET_GROUPS = ("return", "volatility", "price_paths")


@lru_cache(maxsize=1)
def config() -> dict:
    loaded = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    unknown = {m for g in TARGET_GROUPS for m in loaded[g]["enabled"]} - set(_CLASSES)
    if unknown:
        raise ValueError(f"config/models.toml lists unknown models: {sorted(unknown)}")
    return loaded


def model_class(name: str) -> type[BaseForecaster]:
    if name not in _CLASSES:
        raise ValueError(f"unknown model {name!r}; available: {sorted(_CLASSES)}")
    module, cls = _CLASSES[name].split(":")
    return getattr(import_module(f"forecasting.models.{module}"), cls)


def all_models() -> list[str]:
    return list(_CLASSES)


def target_of(name: str) -> str:
    return model_class(name).target


def models_for(target: str) -> list[str]:
    """Every known model in a group, enabled or not."""
    return [n for n in _CLASSES if target_of(n) == target]


def enabled(target: str) -> list[str]:
    names = config()[target]["enabled"]
    return list(dict.fromkeys((["naive"] if target == "return" else []) + names))


def is_heavy(name: str) -> bool:
    return name in config()["heavy"]["models"]


def unavailable_reason(name: str) -> str | None:
    """Why a model can't run in this environment, or None if it can."""
    if not is_heavy(name):
        return None
    from config.settings import settings
    mode = settings.heavy_models
    if mode == "off" or (mode == "auto" and settings.demo_mode):
        return f"{name} is skipped in light mode (set HEAVY_MODELS=on to run it)"
    if importlib.util.find_spec("torch") is None:
        return f"{name} needs PyTorch (pip install -r requirements.txt)"
    return None


def tuned(name: str) -> dict:
    """Settings research/tune.py chose for a network or RL agent; {} for everything else."""
    return config().get("tuned", {}).get(name, {})


def create(name: str, **params) -> BaseForecaster:
    reason = unavailable_reason(name)
    if reason:
        raise ModelUnavailable(reason)
    return model_class(name)(**{**tuned(name), **params})
