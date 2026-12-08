# Role evidence

One row per thing I built for each role, where to find it, how to check it, and what I measured. Status is **measured**, **implemented, not run** or **planned**. All numbers are from [RESULTS.md](../RESULTS.md).

## Summary, one row per role

| Role | Feature built | File(s) | Test / command | Measured result | Status |
|---|---|---|---|---|---|
| SDE | REST API with run repository, Alembic migrations, auth, rate limits, provider cache | `api/`, `database/run_repository.py`, `database/migrations/`, `data_collection/provider_cache.py` | `pytest tests/unit/test_api.py`, `make loadtest` | 295 req/s, p95 110 ms, 0 failures on cached runs | measured |
| AI/ML | Walk-forward study of 13 models incl. CNN-LSTM and GNN-LSTM, locked test, model card | `forecasting/models/`, `research/forecast_study.py`, `docs/forecast_study.md` | `make forecast-study` | MASE@20: naive 5.068, CNN-LSTM 4.961, GNN-LSTM 4.962; no difference after Holm; none of 40 tuned settings beat naive | measured |
| GenAI | One LLM interface with retries, timeouts, versioned prompts, call log, cache, RAG gold set | `llm/`, `prompts/`, `evals/rag_eval.py` | `pytest tests/unit/test_llm_client.py`, `python evals/rag_eval.py` | retrieval recall@8 100% on 22 questions; answer quality not run | measured (partly) |
| Agentic | Traced runs with retries, time limits, LLM budget, approval gate, 20-scenario eval, chat tools | `agents/runtime.py`, `agents/chat.py`, `evals/agent_eval.py` | `python evals/agent_eval.py --snapshot real` | 20/20 scenarios on every measure; chat tool accuracy 95% | measured |
| FDE | Customer config, holdings import, weekly report, discovery/runbook/onboarding | `customers/`, `scripts/weekly_report.py`, `docs/` | `make report` | 67 s for 14 stocks in 2 markets | measured |
| Quant | GARCH family, Monte Carlo, EVT VaR with Kupiec/Christoffersen, PPO/DQN, deflated Sharpe | `risk/`, `rl/`, `research/`, `docs/quant_report.md`, `docs/var_study.md` | `make study`, `make backtest` | 99% VaR breached 0.98% of days (EWMA-normal 2.08%); no strategy beats equal weight | measured |

## Detail, one row per feature

| Role | Feature built | File(s) | Test / command | Measured result | Status |
|---|---|---|---|---|---|
| SDE | REST API: start run, status, trace, approve, ask, health; OpenAPI docs | `api/app.py`, `api/main.py` | `pytest tests/unit/test_api.py` | 12 tests pass | measured |
| SDE | Run repository + Alembic migrations | `database/run_repository.py`, `database/migrations/` | `pytest tests/unit/test_migrations.py` | upgrade = models (`alembic check`), downgrade works | measured |
| SDE | Validation, API keys, token-bucket rate limit | `agents/runtime.py` (`AgentRequest`), `api/app.py` | `test_api.py` | 422 / 401 / 429 with Retry-After | measured |
| SDE | Provider cache with TTL and rate-limit backoff | `data_collection/provider_cache.py` | `pytest tests/unit/test_provider_cache.py` | 10 tests pass | measured |
| SDE | Load test on cached runs | `loadtests/locustfile.py` | `make loadtest` | 295 req/s, p50 25 ms, p95 110 ms, 0 failures | measured |
| SDE | CI/CD, Docker, health check, ADRs | `.github/workflows/`, `Dockerfile`, `docs/adr/` | first push | emulated health `ok` on :7860; image build not run | implemented, not run |
| AI/ML | Four return models, purged and embargoed walk-forward, 864 forecasts per model and horizon | `research/forecast_study.py` | `make forecast-study` | none beats naive; the networks learned drift scaled by volatility (rank correlation 0.96–1.00) | measured |
| AI/ML | Significance, CRPS, interval coverage | `research/forecast_summary.py`, `research/stats.py` | `make forecast-study` | Diebold-Mariano on 36 monthly averages, Holm over 12 tests | measured |
| AI/ML | MLflow tracking (optional), model card | `research/forecast_summary.py --mlflow`, `docs/MODEL_CARD.md` | `python -m research.forecast_summary --mlflow` | 13 runs logged; neural fit 1–14 s for 12 stocks on 2 CPUs | measured |
| AI/ML | Serving latency | `agents/chat.py` (`forecast` tool) | | p50 594 ms, p95 755 ms over 20 calls | measured |
| GenAI | One LLM interface: ollama / groq / gemini / none, retries, timeouts | `llm/client.py` | `pytest tests/unit/test_llm_client.py` | 14 tests pass (mocked HTTP) | measured (hosted providers not live) |
| GenAI | Prompts versioned in files; token/cost/latency log; response cache | `prompts/`, `llm/prompts.py`, `llm/client.py` | `test_llm_client.py` | second identical call cached, cost 0 | measured |
| GenAI | Guardrails: untrusted-text fencing, PII masking | `llm/guards.py` | `test_llm_client.py`, `test_news_sentiment.py` | injection fence and masking tested | measured |
| GenAI | RAG gold set + eval harness | `evals/rag_gold.jsonl`, `evals/rag_eval.py` | `EMBEDDING_PROVIDER=hash python evals/rag_eval.py` | retrieval recall@8 100% on 22 questions; groundedness/refusal not run | measured (retrieval) / implemented, not run (answers) |
| GenAI | Sentiment check on 150 headlines | `evals/sentiment_prelabel.py`, `evals/sentiment_agreement.py` | `evals/run_llm_evals.ps1` | needs Ollama and my labels | implemented, not run |
| Agentic | JSON trace of every run, node retries and time limits, LLM budget | `agents/runtime.py` | `pytest tests/unit/test_agent_runtime.py` | 7 tests pass | measured |
| Agentic | Human approval gate before "recommended" | `agents/nodes/portfolio_node.py`, `database/run_repository.py` | `test_api.py::test_run_lifecycle_from_queued_to_recommended` | only `/approve` flips draft to recommended | measured |
| Agentic | Agent eval, 20 fault scenarios | `evals/agent_eval.py` | `python evals/agent_eval.py --snapshot real` | 20/20 completed, right branch, clear message | measured |
| Agentic | Chat mode with typed tools | `agents/chat.py`, `POST /v1/runs/{id}/ask` | `pytest tests/unit/test_chat.py`; agent eval | tool accuracy 95% (keyword router; 85% before 2 bug fixes); LLM router not measured | measured |
| FDE | Discovery, runbook, onboarding, demo script | `docs/DISCOVERY.md`, `docs/RUNBOOK.md`, `docs/ONBOARDING.md`, `docs/DEMO_SCRIPT.md` | read them | n/a | implemented |
| FDE | Per-customer config + holdings CSV in the customer's own columns | `customers/` | `pytest tests/unit/test_customer_config.py` | 5 tests pass | measured |
| FDE | Weekly report, scheduled | `scripts/weekly_report.py`, `.github/workflows/weekly-report.yml` | `make report` | 67 s for 14 stocks, 2 markets; schedule not run | measured (report) |
| FDE | Time-saved estimate | `RESULTS.md` | n/a | ~2 h 20 min/week under a stated 10 min/stock assumption | planned (needs the firm's real figure) |
| Quant | Walk-forward backtest: no look-ahead, 1-day lag, drift, costs + slippage, monthly rebalance | `research/portfolio_backtest.py` | `make backtest`; `pytest tests/unit/test_research.py` | US Sharpe 0.49 [-0.14, 1.20] vs SPY 0.58, EW 0.78; India 0.39 vs 0.32, 0.65 (over cash) | measured |
| Quant | Volatility models: ARCH, GARCH, EGARCH, GJR-GARCH vs rolling std and EWMA | `forecasting/models/arch_garch_model.py` | `make forecast-study` | lower QLIKE in all 32 comparisons, none significant after Holm | measured |
| Quant | Portfolio VaR: filtered historical + EVT, GARCH + EVT | `risk/ewma_evt_var.py`, `risk/var_backtest.py` | `make var-study` | 99% VaR breached on 0.98% of days over ten portfolios, passes Kupiec and Christoffersen on all ten | measured |
| Quant | Breach-probability model: LightGBM, calibration, SHAP | `risk/breach_model.py` | `make var-study` | no better than volatility alone on Brier score; too few large losses | measured |
| Quant | RL allocation (PPO, DQN), mean-variance, min CVaR | `rl/`, `portfolio/optimizer.py` | `make backtest` | none beats equal weight, tuned or not; DQN Sharpe -0.23 to 0.75 by seed | measured |
| Quant | Black-Scholes, Greeks, implied volatility | `pricing/black_scholes.py` | `pytest tests/unit/test_black_scholes.py` | matches textbook values and finite differences | measured |
| Quant | Bootstrap CIs on every metric, paired Sharpe test, Wilson hit rate, DSR, Holm, DM | `research/stats.py`, `portfolio/significance.py` | `make backtest`, `make study` | all selector–benchmark differences inside 95% CIs | measured |
| Quant | Pinned data snapshot, research notebook, paper-style report | `data/snapshots/2026-12-04/`, `notebooks/research_report.ipynb`, `docs/quant_report.md` | `make notebook` | notebook executes with 0 errors | measured |
