# Agentic Stock Forecaster

A unified stock-selection and analysis application built on the existing Python, Streamlit, Plotly, LangGraph, PostgreSQL/TimescaleDB, Qdrant and Ollama modules.

**Windows quick launch:** double-click `start-dashboard.cmd`. It installs the core requirements in a dedicated `.dashboard-venv` and launches Streamlit with that same interpreter. Stop an older Streamlit instance first if port 8501 is already occupied.

**News/forecasting repair:** News now automatically supports key-free Yahoo recent news and RSS. Forecasting can use bundled verified 2026 exchange sessions when the calendar dependency is missing. Missing/non-finite numerical results are saved as JSON null instead of causing a persistence error. See [repair notes](docs/NEWS_FORECAST_REPAIR.md).

## Launch

Use Python 3.12 from the repository directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-core.txt
# Only for a new installation; do not overwrite an existing .env:
Copy-Item .env.example .env
python -m streamlit run dashboard/app.py
```

On macOS/Linux activate with `source .venv/bin/activate` and copy the environment example with `cp`. Open the address printed by Streamlit, normally `http://localhost:8501`.

Yahoo historical data and recent news do not require an API key. Existing PostgreSQL history can also be selected. Optionally add `FINNHUB_API_KEY` to use Finnhub news. Start local Ollama and install the configured model (default `qwen3:4b`) for Ask and optional news sentiment. Core analysis remains usable when these optional services are unavailable.

For optional semantic retrieval, start Qdrant, run `ollama pull nomic-embed-text`, and use **Index current run documents** in Ask. Structured numerical results are accessible without Qdrant. Existing infrastructure can be started with `docker compose up -d postgres qdrant`; configure `.env` to match. Set `PERSIST_POSTGRES=true` to mirror run snapshots to PostgreSQL. Local snapshots are always attempted under `data/runs/`.

NHITS is optional. Install the original full `requirements.txt` in an environment with adequate memory to use NeuralForecast and retained graph-ML tools. The core installation offers naive, drift, ETS, Theta, ARIMA and lag-ridge forecasts without installing Torch. The retained Dockerfile builds the full environment; a core Docker build is not provided.

## Workflow

1. **Stock Selection:** country, sectors, exact N, historical periods, maximum allocation, risk preference and future forecast horizon. Select and Analyze Stocks collects history, checks eligibility, selects and allocates exactly N stocks, then computes core analyses. The universe is explicitly curated, not every exchange listing.
2. **Fundamentals:** metric provenance, missing-data states, selected-stock comparisons and financial health.
3. **Technicals:** adjusted candlesticks, volume, moving averages, RSI, MACD, Bollinger Bands, ATR and documented price levels.
4. **Correlation & Graph:** aligned-return correlations, signed relationships and normalized performance.
5. **Forecasting:** on-demand model comparison, separate chronological validation/calibration/holdout blocks and model-specific exploratory prediction bands.
6. **Risk:** latest daily risk and dependence-aware forward basket scenarios.
7. **Critics:** balanced, evidence-linked buying/waiting considerations, missing evidence and review triggers.
8. **News:** per-stock target counts, dates, deduplication, relevance and optional uncertain local-model sentiment.
9. **Ask:** current-run structured retrieval, deterministic comparisons and optional Qdrant documents.

All sections share one UUID-tagged analysis context. New selections invalidate old analysis; ordinary widget interactions preserve the active run. Separate Portfolio, Factor Ranking and Backtest pages have been removed; useful backend modules remain.

## Tests and methods

```text
python -m pytest tests/unit -q
python -m ruff check .
python -m pip check
```

See [methodology and architecture](docs/UNIFIED_WORKFLOW.md) for ranking formulas, positive allocation constraints, chronological evaluation, calendar coverage, interval limitations, risk assumptions, caching and persistence. See [verification results](docs/VERIFICATION.md) for tests actually run and provider/service limitations.

Historical returns are not guaranteed future returns. Forecast accuracy is not strategy profitability. Today's curated selections have survivorship and selection bias. Financial snapshots are current provider summaries, not audited point-in-time historical filings. The [legacy documentation](docs/LEGACY_README.md) covers retained CLI modules and earlier architecture; it does not describe the new dashboard navigation.
