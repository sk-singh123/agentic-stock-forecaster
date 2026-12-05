# Agentic AI Stock Selection and Forecasting System — Project Summary and Verified Results

*Compiled 24 Nov 2026 from this folder's code, `README*.md`, `docs/VERIFICATION.md` (dated 30 Sep 2026) and `.github/workflows/ci.yml`. Every number below was checked against those files.*

## What the project is

An end-to-end AI research tool for picking stocks. An investor selects stocks, and the system:
- screens them
- computes fundamentals and risk
- forecasts prices with several models
- explains **why** each stock was picked, with balanced reasons to buy or to wait

It is orchestrated by a **LangGraph agent**. Explanations come from a **grounded RAG explainer** and a **local LLM**, and everything is shown in a **Streamlit dashboard**.

Original build: IIT Ropar (Feb–Apr 2026). Upgraded and re-verified: Sep 2026.

## Tech stack

Python 3.12 · LangGraph · Ollama (local LLM, Qwen 3) · Qdrant (vector store) · PostgreSQL / TimescaleDB · statsmodels · PyTorch / NeuralForecast (NHITS, optional) · Streamlit + Plotly · Docker / docker-compose · pytest, ruff · GitHub Actions CI

Data sources (4): **yfinance, Alpha Vantage, SEC EDGAR (XBRL filings), Finnhub** (news), plus Yahoo news/RSS.

## How it works

1. **LangGraph agent (8 main stages, 2 conditional branches):** data → screening → correlation → graph build → forecasting → risk → critic → explainer.
   - Stocks that fail screening never reach forecasting.
   - If Ollama or Qdrant is unreachable, the LLM/RAG steps are skipped instead of crashing the run.
2. **Fundamentals:** 11 financial ratios (margins, ROE/ROA, leverage, FCF, P/E, P/B), with per-rule screening reasons and percentile ranking.
3. **Forecasting (7-model suite):**
   - naive and drift baselines
   - ARIMA, with differencing chosen by an ADF stationarity test and the order chosen by AIC
   - damped-trend exponential smoothing and the Theta method
   - an inverse-error-weighted ensemble
   - NHITS deep learning (optional)

   All models use chronological validation, calibration and holdout blocks, so there is no future-data leakage.
4. **Risk:** volatility, max drawdown, historical VaR/CVaR, Sharpe, beta and concentration. Portfolio weights are capped at 30% per stock.
5. **News sentiment with a local LLM:** strict JSON output with retries and a 30-second timeout. Headlines are treated as untrusted data, which guards against prompt injection.
6. **Grounded RAG explainer (Qdrant + Ollama):** answers only from retrieved facts, and says when the context is insufficient.
7. **Rule-based critic:** lowers confidence when models disagree or when a forecast move is within backtested error. It lists evidence-linked reasons to buy or wait, missing evidence and review triggers.
8. **Streamlit dashboard:** 9 sections sharing one UUID-tagged analysis run. A new selection invalidates old analysis.

## Verified results (`docs/VERIFICATION.md`, 30 Sep 2026)

| Check | Result |
|---|---|
| Full regression suite | **452 passed, 2 skipped** in **57.74 s** (up from 421 before the upgrade) |
| Unified workflow + Streamlit end-to-end tests | **32 passed**, including a cutoff test proving data after the selection date cannot affect rankings |
| News timeout/retry tests | **43 passed** (with the unified tests) |
| `ruff check` / `pip check` | Passed / no broken requirements |
| Streamlit health check | `ok` on port 8501 |
| Live selection run (US tech) | **4 stocks**, weights summing to **1.0**, min **20.21%**, max **27.50%**, **30% cap** respected, no errors |
| Live forecast run | naive, drift, ETS, Theta and lag-ridge all fitted with **no model failures** |
| Live data smoke test | Yahoo prices for AAPL and TCS.NS; **14 company metrics** each |
| CI | GitHub Actions workflow present |

## Resume bullets (as on the AiSensy resume)

- Developed **LangGraph agent** (**8 stages, 2 conditional branches**) over **4 market, financial and news sources** that screens stocks, forecasts with **7 models** and explains picks, skipping LLM steps if Ollama/Qdrant fail;
- Added **grounded RAG explainer** (Qdrant, Ollama) that answers only from retrieved facts or flags missing context, and **local-LLM news sentiment** with strict JSON output and **prompt-injection guardrails**;
- Built rule-based **critic node** that lowers confidence when models disagree or a forecast move is within backtested error; **450+ automated tests**, leakage-free chronological backtests and **GitHub Actions CI**;

## Be honest about this in interviews

- **PostgreSQL, Qdrant and Ollama were not live-tested** in the verification run. Their paths are tested with SQLite and mocks, including the "service unavailable" fallback.
- **NHITS is implemented but was not trained**, because Torch and NeuralForecast weren't installed. The 2 skipped tests are optional Torch graph exports.
- **ARIMA** is covered by automated tests but was not in the live 5-model run.
- **No authenticated Finnhub news call** was made. News handling is tested with fixtures.
- The README mentions MAPE "around 2% at a 14-day horizon" only as a realistic range, **not a measured result**, so don't quote it as one.
- Forecast bands are exploratory, and the app is a research tool, not investment advice.
