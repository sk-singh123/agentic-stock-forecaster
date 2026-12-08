"""Whole dashboard flow in demo mode, as a separate process with the Space's environment."""

import json
import os
import subprocess
import sys
from pathlib import Path

from config.market_universe import all_candidates
from tests.snapshot_fixture import write_snapshot

ROOT = Path(__file__).resolve().parents[2]


def test_demo_mode_runs_select_to_ask_with_no_keys_or_services(tmp_path):
    symbols = {s: "Technology" for s in all_candidates("US")} | {"SPY": "Benchmark"}
    folder = write_snapshot(tmp_path / "snap", symbols)
    env = {**os.environ, "DEMO_MODE": "true", "DATA_SNAPSHOT_DIR": str(folder), "LLM_PROVIDER": "none",
           "DATABASE_URL": f"sqlite:///{tmp_path}/app.db", "PERSIST_POSTGRES": "true",
           "QDRANT_MODE": "local", "QDRANT_LOCAL_PATH": str(tmp_path / "qdrant"), "EMBEDDING_PROVIDER": "hash",
           "LLM_CALL_LOG": str(tmp_path / "llm.jsonl"), "FINNHUB_API_KEY": "", "GROQ_API_KEY": "", "GEMINI_API_KEY": ""}
    out = tmp_path / "summary.json"
    done = subprocess.run([sys.executable, "scripts/demo_smoke.py", "--n", "4", "--models", "naive,arima,garch,mc_gbm,cnn_lstm",
                           "--out", str(out)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    summary = json.loads(out.read_text())
    assert summary["source"] == "Bundled snapshot" and len(summary["symbols"]) == 4
    for f in summary["forecasts"].values():
        assert f["fitted"] == ["arima", "naive"] and f["volatility"] in ("garch", "rolling_std") and f["distribution"] == "mc_gbm"
        assert "light mode" in f["skipped"]["cnn_lstm"]
    assert set(summary["critics"]) == set(summary["symbols"])
    assert summary["skipped_llm_steps"] == ["ask", "news_sentiment"]
    assert "LLM_PROVIDER=none" in summary["ask"]["answer"]
