> This is the September 2026 verification record, kept for history. Current numbers are in [RESULTS.md](../RESULTS.md). The NSE calendar limit described below is fixed (weekday fallback with a warning), and most of the forecasting models it names have since been replaced.

# Verification performed — 2026-09-30

## Automated verification

- Python 3.12.14, Windows, isolated workspace virtual environment.
- Original unit suite before the upgrade: **421 passed, 2 skipped**.
- Complete regression suite: **452 passed, 2 skipped**, 60 warnings, in 57.74 seconds. A clean full rerun was performed after updating the existing Ollama mock to assert the newly added 30-second timeout. The final focused rerun below also includes the subsequently added selection-cutoff test.
- Final focused unified workflow and Streamlit end-to-end tests: **32 passed**. These include a final cutoff regression proving that observations after a requested selection date cannot affect rankings or allocation covariance.
- News timeout/retry tests plus the then-current unified tests: **43 passed**.
- `python -m ruff check .`: **passed**.
- `python -m pip check`: **no broken requirements** in the tested core environment.
- Streamlit started successfully on `127.0.0.1:8501`; `/_stcore/health` returned **ok**.

The Streamlit test performs actual UI interactions with deterministic provider fixtures: select five stocks, navigate all nine sections, run forecasts, return to Stock Selection, select four stocks, and verify that the run ID changes and prior forecasts/news are cleared. It does not represent a browser screenshot review or an external-provider integration test.

The two skipped tests exercise optional Torch/PyTorch Geometric graph exports. Torch and NeuralForecast were not installed or trained in this environment. NHITS integration remains implemented, optional and failure-isolated, but not live-verified. No claims are made about a tested CUDA environment or full Docker build.

## Live provider checks

- Yahoo historical prices: AAPL **25 rows**, TCS.NS **26 rows**, last observed date **2026-09-29**, in the requested short-window smoke test.
- Yahoo company snapshots: **14 available metrics each** for AAPL and TCS.NS in the smoke test. Availability varies with provider responses and sector applicability.
- A separate live US technology selection: **4 distinct stocks**, weights totaling **1.0**, minimum **20.21%**, maximum **27.50%**, with a **30% cap**. Core analysis reported no errors and produced risk results and financial metric tables for all four stocks.
- Live chronological forecasts for one of those selected stocks successfully fit **naive, drift, ETS, Theta and lag-ridge**, with no model failures. Forecast dates were generated from the actual provider cutoff; different Yahoo requests can return different latest bars, which the UI identifies.
- ARIMA is covered by the automated existing model tests and optional dashboard path; it was not included in the separate live five-model smoke run.

## Infrastructure and limitations

PostgreSQL, Qdrant and local Ollama were not reachable in the local socket checks. PostgreSQL query adapters and run persistence are tested with SQLite/mocks; Qdrant run/revision filtering and unavailable Ollama handling are tested without live services. Authenticated infrastructure integration, live Ollama answers/embeddings and live generated news sentiment therefore remain unverified.

No authenticated Finnhub news request was made during verification. News requires a valid configured API key and provider coverage; the normalizer, per-stock limits, date filters, relevance checks, deduplication and failure paths are tested with controlled provider responses. India company-news coverage depends on the provider subscription and symbol support.

The calendar package's NSE coverage extends through 2026. The app refuses later India forecast dates until the calendar is updated. Provider reporting periods are not fully audited point-in-time financial data. Model-specific bands are exploratory calibrated ranges with observed held-out coverage, not promised 95% intervals. Joint bootstrap scenarios condition on recent historical dependence and do not promise real-world loss probabilities.

## Delivery contents

The upgraded source is in this repository. The release archive excludes `.env`, Git metadata, Python/test caches, training logs and generated run files. The original supplied `.env` is preserved only in the extracted working repository and is not included in the release archive. Use the sanitized `.env.example` for new installations.
