"""
Deep learning forecaster: NHITS via NeuralForecast.
Verified working end-to-end on the user's machine (real training run,
real forecast output) — see Phase 11 manual verification.

Fine-tuning applied here: `val_size` reserves a small held-out slice of
the training data, combined with `early_stop_patience_steps` on the model
itself, so training stops once validation loss stops improving instead
of always running the full max_steps regardless of whether it's still
helping. This tends to generalize better (less overfitting to the
training window) and is often also faster in practice, not just more
accurate — a fit that's converged doesn't need to keep running.

NOTE on logger=False / enable_checkpointing=False: this project doesn't
need PyTorch Lightning's training logs or checkpoints for a forecasting
run, and disabling them removes the root cause of a real concurrency bug
found in ForecastingEngine's parallel model fitting — Lightning's default
logger auto-picks the next `lightning_logs/version_N` directory by
scanning the filesystem, which can race and crash when two Trainers are
constructed close together in time.

GPU handling (for shared 8GB-VRAM / 16GB-RAM setups running an Ollama
chat model too): `accelerator` defaults to `settings.nhits_accelerator`
("auto" — use the GPU if one's available). Two things make this safe to
leave as GPU rather than forcing CPU:

  1. If the GPU fit fails for ANY reason (CUDA OOM, a driver/DLL load
     failure, whatever) and we weren't already on CPU, `fit()` catches it,
     logs a warning, and retries once on CPU automatically. The model
     always ends up trained one way or another — a GPU hiccup never
     crashes this model's slot in ForecastingEngine's suite.
  2. After every fit()/predict(), `torch.cuda.empty_cache()` releases
     PyTorch's cached (but unused) GPU memory back to the driver. Without
     this, memory NHITS allocated during training can stay reserved by
     this process for as long as it keeps running — which matters
     specifically when forecasting_node runs before rag/explainer nodes
     in the SAME process (run_agent.py), since Ollama runs as a separate
     process sharing the same physical GPU and can only use VRAM this
     process has actually given back.

If your machine has a small/fixed Windows pagefile, a CUDA-enabled torch
build can fail to even import with "[WinError 1455] The paging file is
too small" — that's an OS-level virtual memory limit, not something this
retry logic can route around (enlarging the pagefile, or installing a
CPU-only torch build, are the two real fixes — see requirements.txt).

NONE of logger=False, enable_checkpointing=False, early_stop_patience_steps,
or val_size are verified against a live neuralforecast install in this
sandbox (no torch here). If any errors as an unrecognized argument on
your machine, tell me and I'll adjust — the installed neuralforecast
version may expose these under a slightly different name.
"""

import logging

import numpy as np
import pandas as pd

from config.settings import settings

logger = logging.getLogger(__name__)


class NHITSForecaster:
    name = "nhits"

    def __init__(
        self,
        horizon: int,
        input_size: int | None = None,
        max_steps: int = 100,
        accelerator: str | None = None,
    ):
        self.horizon = horizon
        self.input_size = input_size or max(2 * horizon, 30)
        self.max_steps = max_steps
        self.accelerator = accelerator if accelerator is not None else settings.nhits_accelerator
        self._nf = None

    def _build_nf(self, accelerator: str):
        from neuralforecast import NeuralForecast
        from neuralforecast.models import NHITS

        model = NHITS(
            h=self.horizon,
            input_size=self.input_size,
            max_steps=self.max_steps,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            early_stop_patience_steps=5,
            accelerator=accelerator,
            devices=1,
        )
        return NeuralForecast(models=[model], freq="D")

    def _free_gpu_memory(self) -> None:
        """Best-effort release of PyTorch's cached GPU memory back to the driver.
        Never let a cleanup failure mask the actual fit/predict result."""
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def fit(self, train: pd.Series) -> "NHITSForecaster":
        df = pd.DataFrame(
            {
                "unique_id": "series",
                # Model observations represent exchange sessions. Use a regular
                # synthetic training index; application maps horizons back to
                # the real exchange calendar without filling weekends as prices.
                "ds": pd.date_range("2000-01-01", periods=len(train), freq="D"),
                "y": train.to_numpy(),
            }
        )
        # val_size reserves the last `horizon` points of training data to
        # monitor for early stopping — same length as what we're forecasting,
        # a reasonable proxy for "does this generalize to a horizon-length window."
        # Tradeoff worth knowing: on a short backtest training window, reserving
        # this much for validation can leave too little to actually train on —
        # if that happens, this model's fit fails and is reported as an "error"
        # for just this one model (ForecastingEngine's existing per-model error
        # isolation), not a crash of the whole suite.
        accelerator = self.accelerator
        try:
            self._nf = self._build_nf(accelerator)
            self._nf.fit(df=df, val_size=self.horizon)
        except Exception as exc:
            if accelerator == "cpu":
                raise  # already on CPU — nothing left to fall back to
            logger.warning(
                "NHITS: fit on accelerator='%s' failed (%s: %s), retrying on CPU",
                accelerator, type(exc).__name__, exc,
            )
            accelerator = "cpu"
            self._nf = self._build_nf(accelerator)
            self._nf.fit(df=df, val_size=self.horizon)
        finally:
            self._free_gpu_memory()
        return self

    def predict(self, horizon: int | None = None) -> np.ndarray:
        if self._nf is None:
            raise RuntimeError("call fit() before predict()")
        if horizon is not None and horizon != self.horizon:
            raise ValueError(f"This model was fit with horizon={self.horizon}, cannot predict {horizon} steps")
        try:
            forecast_df = self._nf.predict()
        finally:
            self._free_gpu_memory()
        return forecast_df["NHITS"].to_numpy()
