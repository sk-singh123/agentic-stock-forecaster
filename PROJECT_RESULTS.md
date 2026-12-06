# Agentic AI stock selection and forecasting: project summary

*Updated 6 December 2026. Every number comes from [RESULTS.md](RESULTS.md); the September 2026 record is in `docs/VERIFICATION.md`.*

## What it is

A LangGraph agent for US and Indian large caps. It screens a watchlist, measures risk and correlation, forecasts with seven models, raises evidence-linked objections through a rule-based critic, and drafts a capped portfolio that becomes "recommended" only after a person approves it. You can use it through a Streamlit dashboard, a FastAPI service with OpenAPI docs, or a weekly Markdown report for a configured customer. Light mode runs on a free Hugging Face Space with bundled data, SQLite, embedded Qdrant and no API keys.

Original build: IIT Ropar, February–April 2026. Upgraded in August and September 2026, and to this production version in December 2026.

## Stack

Python 3.12, LangGraph, FastAPI, Streamlit, SQLAlchemy and Alembic (SQLite or TimescaleDB), Qdrant (embedded or server), statsmodels, NeuralForecast/PyTorch (NHITS), MLflow, Locust, pytest, ruff, Docker, GitHub Actions. LLMs through one HTTP client: Ollama (Qwen 3), Groq, Gemini, or none.

## Measured (December 2026)

| Area | Result |
|---|---|
| Tests | 550 passed, 2 skipped; 90% coverage of library modules |
| Forecast study, 24 stocks × 24 monthly origins × 4 horizons | no statistical model beats naive after Holm (MASE at 10 sessions: naive 4.448, best other 4.451) |
| NHITS under the same protocol | significantly worse at every horizon (MASE 5.951 at 10 sessions); upward bias of +1.78% forecast against +0.93% realised over 20 sessions |
| Walk-forward selector backtest, 2019–2026, 15 bps costs | Sharpe: US 0.72 against SPY 0.79 and equal weight 1.00; India 0.78 against NIFTY 0.69 and equal weight 1.06; all differences inside 95% CIs; smaller drawdowns than the market in both |
| Agent eval, 20 fault scenarios | 20/20 completed, right branch, clear message |
| API load test (cached runs, 50 users, 1 worker) | 346.7 req/s, p95 38 ms, 0 failures |
| RAG retrieval recall@8 | 90.9% on a 30-question gold set |
| Weekly customer report | 67 s for 14 stocks in 2 markets |

## Be honest about this in interviews

- No live PostgreSQL, Qdrant server, Ollama, Groq or Gemini call was made in this upgrade. Those paths are tested with SQLite, embedded Qdrant and mocked HTTP.
- The Docker image and the CI workflows haven't run yet. They run on the first push. The container setup was checked in emulation (health `ok` on port 7860).
- There are no measured LLM answer-quality numbers yet. The gold set is unreviewed.
- The old README line "MAPE around 2% at a 14-day horizon" was never measured, and it's wrong: naive MAPE is 3.98% at 10 sessions and 5.75% at 20.
- The forecasts don't beat naive, and the selector doesn't beat equal weight. Say so; the evidence is the strong part.

Resume wording per role is in `RESUME_BULLETS.md`; interview prep is in `docs/INTERVIEW_NOTES.md`.
