# Role evidence

One row per thing I built for each role, where to find it, how to check it, and what I measured. Status is **measured**, **implemented, not run** or **planned**. All numbers are from [RESULTS.md](../RESULTS.md).

## Summary, one row per role

| Role | Feature built | File(s) | Test / command | Measured result | Status |
|---|---|---|---|---|---|
| SDE | REST API with run repository, Alembic migrations, auth, rate limits, provider cache | `api/`, `database/run_repository.py`, `database/migrations/`, `data_collection/provider_cache.py` | `pytest tests/unit/test_api.py`, `make loadtest` | 346.7 req/s, p95 38 ms, 0 failures on cached runs | measured |
| AI/ML | Rolling-origin study of 7 models incl. NHITS, MLflow, model card | `research/`, `docs/forecast_study.md`, `docs/MODEL_CARD.md` | `make study` | MASE@10: naive 4.448, best other 4.451, NHITS 5.951 | measured |
| GenAI | One LLM interface with retries, timeouts, versioned prompts, call log, cache, RAG gold set | `llm/`, `prompts/`, `evals/rag_eval.py` | `pytest tests/unit/test_llm_client.py`, `python evals/rag_eval.py` | retrieval recall@8 90.9%; answer quality not run | measured (partly) |
| Agentic | Traced runs with retries, time limits, LLM budget, approval gate, 20-scenario eval, chat tools | `agents/runtime.py`, `agents/chat.py`, `evals/agent_eval.py` | `python evals/agent_eval.py --snapshot real` | 20/20 scenarios on every measure; chat tool accuracy 95% | measured |
| FDE | Customer config, holdings import, weekly report, discovery/runbook/onboarding | `customers/`, `scripts/weekly_report.py`, `docs/` | `make report` | 67 s for 14 stocks in 2 markets | measured |
| Quant | Walk-forward backtest with costs, bootstrap CIs, DSR, pinned snapshot, notebook | `research/portfolio_backtest.py`, `docs/quant_report.md`, `notebooks/` | `make backtest` | Sharpe US 0.72 vs SPY 0.79, India 0.78 vs NIFTY 0.69; no edge over equal weight | measured |

## Detail, one row per feature

| Role | Feature built | File(s) | Test / command | Measured result | Status |
|---|---|---|---|---|---|
| SDE | REST API: start run, status, trace, approve, ask, health; OpenAPI docs | `api/app.py`, `api/main.py` | `pytest tests/unit/test_api.py` | 12 tests pass | measured |
| SDE | Run repository + Alembic migrations | `database/run_repository.py`, `database/migrations/` | `pytest tests/unit/test_migrations.py` | upgrade = models (`alembic check`), downgrade works | measured |
| SDE | Validation, API keys, token-bucket rate limit | `agents/runtime.py` (`AgentRequest`), `api/app.py` | `test_api.py` | 422 / 401 / 429 with Retry-After | measured |
| SDE | Provider cache with TTL and rate-limit backoff | `data_collection/provider_cache.py` | `pytest tests/unit/test_provider_cache.py` | 10 tests pass | measured |
| SDE | Load test on cached runs | `loadtests/locustfile.py` | `make loadtest` | 346.7 req/s, p50 10 ms, p95 38 ms, 0 failures | measured |
| SDE | CI/CD, Docker, health check, ADRs | `.github/workflows/`, `Dockerfile`, `docs/adr/` | first push | emulated health `ok` on :7860; image build not run | implemented, not run |
| AI/ML | Rolling-origin study, 7 models incl. NHITS, same windows | `research/forecast_study.py`, `research/forecast_summary.py` | `make study` | MASE@10: naive 4.448, ARIMA 4.451, NHITS 5.951 | measured |
| AI/ML | Significance + CIs + error analysis | `research/forecast_summary.py`, `research/stats.py` | `make study` | no model beats naive after Holm; NHITS worse (p<0.01); worst after volatile periods | measured |
| AI/ML | MLflow tracking, model card, versioned artifacts | `mlruns.db`, `docs/MODEL_CARD.md`, `artifacts/models/` | `make study` | 7 runs logged; NHITS 24.6 s/fit on CPU | measured |
| AI/ML | Serving latency | `agents/chat.py` (`forecast` tool) | timing script in RESULTS.md | p50 539 ms, p95 728 ms | measured |
| GenAI | One LLM interface: ollama / groq / gemini / none, retries, timeouts | `llm/client.py` | `pytest tests/unit/test_llm_client.py` | 14 tests pass (mocked HTTP) | measured (hosted providers not live) |
| GenAI | Prompts versioned in files; token/cost/latency log; response cache | `prompts/`, `llm/prompts.py`, `llm/client.py` | `test_llm_client.py` | second identical call cached, cost 0 | measured |
| GenAI | Guardrails: untrusted-text fencing, PII masking | `llm/guards.py` | `test_llm_client.py`, `test_news_sentiment.py` | injection fence and masking tested | measured |
| GenAI | RAG gold set + eval harness | `evals/rag_gold.jsonl`, `evals/rag_eval.py` | `EMBEDDING_PROVIDER=hash python evals/rag_eval.py` | retrieval recall@8 90.9%; groundedness/refusal not run | measured (retrieval) / implemented, not run (answers) |
| GenAI | Sentiment check on 150 headlines | `evals/sentiment_prelabel.py`, `evals/sentiment_agreement.py` | `evals/run_llm_evals.ps1` | needs Ollama and my labels | implemented, not run |
| Agentic | JSON trace of every run, node retries and time limits, LLM budget | `agents/runtime.py` | `pytest tests/unit/test_agent_runtime.py` | 7 tests pass | measured |
| Agentic | Human approval gate before "recommended" | `agents/nodes/portfolio_node.py`, `database/run_repository.py` | `test_api.py::test_run_lifecycle_from_queued_to_recommended` | only `/approve` flips draft to recommended | measured |
| Agentic | Agent eval, 20 fault scenarios | `evals/agent_eval.py` | `python evals/agent_eval.py --snapshot real` | 20/20 completed, right branch, clear message | measured |
| Agentic | Chat mode with typed tools | `agents/chat.py`, `POST /v1/runs/{id}/ask` | `pytest tests/unit/test_chat.py`; agent eval | tool accuracy 95% (keyword router; 85% before 2 bug fixes); LLM router not measured | measured |
| FDE | Discovery, runbook, onboarding, demo script | `docs/DISCOVERY.md`, `docs/RUNBOOK.md`, `docs/ONBOARDING.md`, `docs/DEMO_SCRIPT.md` | read them | n/a | implemented |
| FDE | Per-customer config + holdings CSV in the customer's own columns | `customers/` | `pytest tests/unit/test_customer_config.py` | 5 tests pass | measured |
| FDE | Weekly report, scheduled | `scripts/weekly_report.py`, `.github/workflows/weekly-report.yml` | `make report` | 67 s for 14 stocks, 2 markets; schedule not run | measured (report) |
| FDE | Time-saved estimate | `RESULTS.md` | n/a | ~2 h 20 min/week under a stated 10 min/stock assumption | planned (needs the firm's real figure) |
| Quant | Walk-forward backtest: no look-ahead, 1-day lag, drift, costs + slippage, monthly rebalance | `research/portfolio_backtest.py` | `make backtest`; `pytest tests/unit/test_research.py` | US Sharpe 0.72 [0.07, 1.47] vs SPY 0.79, EW 1.00; India 0.78 vs 0.69, 1.06 | measured |
| Quant | Bootstrap CIs on every metric, paired Sharpe test, Wilson hit rate, DSR, Holm, DM | `research/stats.py`, `portfolio/significance.py` | `make backtest`, `make study` | all selector–benchmark differences inside 95% CIs | measured |
| Quant | Pinned data snapshot, research notebook, paper-style report | `data/snapshots/2026-12-04/`, `notebooks/research_report.ipynb`, `docs/quant_report.md` | `make notebook` | notebook executes with 0 errors | measured |
