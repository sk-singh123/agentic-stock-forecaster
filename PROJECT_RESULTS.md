# Agentic AI stock selection and forecasting: project summary

*Updated 9 December 2026. Every number comes from [RESULTS.md](RESULTS.md); the September 2026 record is in `docs/VERIFICATION.md`.*

## What it is

A LangGraph agent for US and Indian large caps. It screens a watchlist, measures risk and correlation, forecasts returns, volatility and price ranges with thirteen models, measures portfolio VaR, raises evidence-linked objections through a rule-based critic, and drafts a capped portfolio that becomes "recommended" only after a person approves it. You can use it through a Streamlit dashboard, a FastAPI service with OpenAPI docs, or a weekly Markdown report for a configured customer. Light mode runs on a free Hugging Face Space with bundled data, SQLite, embedded Qdrant and no API keys.

Original build: IIT Ropar, February–April 2026. Upgraded in August and September 2026, and to this production version in December 2026.

## Stack

Python 3.12, LangGraph, FastAPI, Streamlit, SQLAlchemy and Alembic (SQLite or TimescaleDB), Qdrant (embedded or server), statsmodels, arch, PyTorch, PyTorch Geometric, Stable-Baselines3, LightGBM, SHAP, MLflow, Locust, pytest, ruff, Docker, GitHub Actions. LLMs through one HTTP client: Ollama (Qwen 3), Groq, Gemini, or none.

## Measured (December 2026)

| Area | Result |
|---|---|
| Tests | 750 passed, 3 deselected; 70% coverage |
| Return forecasts: 24 stocks, 36 monthly dates, locked test | no model (ARIMA, CNN-LSTM, GNN-LSTM) beats naive after Holm; none of 40 tuned network settings did either |
| Volatility forecasts | GARCH family ahead of rolling std and EWMA in all 32 comparisons, none significant |
| Portfolio VaR, 2020–2026 | filtered historical + EVT: 99% VaR breached on 0.98% of days, passes all coverage tests; EWMA-normal 2.08%, fails all |
| Strategies, locked test | none of eleven, including PPO and DQN, beats equal weight |
| Stock selector, 2019–2026 | Sharpe: US 0.49 against SPY 0.58 and equal weight 0.78; India 0.39 against NIFTY 0.32 and equal weight 0.65; all differences inside 95% CIs |
| Agent eval, 20 fault scenarios | 20/20 completed, right branch, clear message |
| API load test (cached runs, 50 users, 1 worker) | 295 req/s, p95 110 ms, 0 failures |
| RAG retrieval recall@8 | 22 of 22 answerable questions on the gold set |
| Weekly customer report | 67 s for 14 stocks in 2 markets |

## Be honest about this in interviews

- No live PostgreSQL, Qdrant server, Ollama, Groq or Gemini call was made in this upgrade. Those paths are tested with SQLite, embedded Qdrant and mocked HTTP.
- The CI workflows haven't run on GitHub yet. The Docker image was built and tested on a stand-in base image, not the official one.
- There are no measured LLM answer-quality numbers yet. The gold set is unreviewed.
- The old README line "MAPE around 2% at a 14-day horizon" was never measured, and it's wrong: naive MAPE is 3.98% at 10 sessions and 5.75% at 20.
- The return forecasts don't beat naive, the breach model doesn't beat volatility, and nothing beats equal weight. Say so; the evidence is the strong part.

Resume wording per role is in `RESUME_BULLETS.md`; interview prep is in `docs/INTERVIEW_NOTES.md`.
