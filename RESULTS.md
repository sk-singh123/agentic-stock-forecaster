# Results

Every number in this repository's README, reports and resume notes comes from this file. Forecast, VaR, portfolio, test and agent results come from commands run on **8–9 December 2026** in a cloud workspace (Linux x86_64, 2 CPUs, Python 3.12.3). Sections marked *6 December* were measured before the models were replaced and weren't re-run. Market data is the bundled snapshot `data/snapshots/2026-12-04` (yfinance 1.5.1, made on 6 Dec 2026, file hashes in its manifest). The labels are **measured**, **implemented, not run** and **not verified**.

## Tests and code quality (measured)

| Check | Command | Result |
|---|---|---|
| Full suite | `make test` | 750 passed, 3 deselected, 0 failed (4 min 26 s) |
| Coverage | `make test` | 70% of 9,910 statements |
| Light install (`requirements-dev.txt` only) | `pytest` | 715 passed, 6 skipped, 3 deselected, 0 failed |
| Lint | `ruff check .` | clean |

The 3 deselected tests need a live PostgreSQL, Qdrant and Ollama. Without PyTorch, gymnasium and LightGBM (the light install), tests for the neural models, RL agents and LightGBM are skipped.

## MUST items

| Item | Evidence | Result |
|---|---|---|
| NSE calendar past 2026 | `tests/unit/test_unified_workflow.py::test_india_forecast_into_2027_falls_back_to_weekdays_with_warning` and 3 more | measured: 2027 India dates are weekdays, with the warning "NSE holidays are only verified through 2026"; NYSE 2027 holidays come from rules, with no warning. `pandas-market-calendars` 5.4.0 and 5.7.0 both stop NSE holidays at 2026, and NSE hadn't published 2027's list (Choice India, 16 Nov 2026) |
| LLM switch `ollama` / `groq` / `gemini` / `none` | `tests/unit/test_llm_client.py` (14 tests) | measured with mocked HTTP: JSON mode, bearer key, retry on 429/5xx, no retry on 401, a 30 s timeout, PII masking, untrusted-text fencing. **Groq and Gemini were not called live** (not reachable from the workspace, no key given) |
| Demo run, `LLM_PROVIDER=none`, real snapshot | `python scripts/demo_smoke.py --country US` and `--country India` | measured, both completed with no errors, 5 stocks each. Selection and analysis 6.8 s; forecasts 25 s. Ask and news sentiment marked skipped with the reason |
| Light-mode container | clean venv from `requirements-lock.txt`, Dockerfile environment, non-root user | measured in emulation: `/_stcore/health` returns HTTP 200 `ok` within 3 s on port 7860. **The Docker image itself was not built here** (Docker Hub blocked in the workspace); the CI `docker` job builds it and checks uid 1000. In my emulation the user's uid was 30033 |
| CI | `.github/workflows/ci.yml` | implemented, not run: lint, tests with coverage, a demo E2E, Docker build and health, `detect-secrets`, and a weekly live-provider check (Mondays 03:17 UTC). It runs on the first push |

## SDE (R1), 6 December

| What | Command | Result |
|---|---|---|
| API contract | `pytest tests/unit/test_api.py` | 12 tests: lifecycle, reuse of identical runs, 422 validation, 401 auth, 429 with Retry-After, 409 approval refusal, crash recorded, OpenAPI lists all 6 endpoints |
| Load test, cached runs | `locust -f loadtests/locustfile.py -u 50 -r 10 -t 60s`, 1 uvicorn worker, SQLite, Locust on the same 2-vCPU machine | **20,804 requests, 0 failures, 346.7 req/s; p50 10 ms, p95 38 ms, p99 110 ms.** Reused `POST /v1/runs`: p50 11 ms, p95 41 ms |
| A fresh agent run through the API | `POST /v1/runs` with 6 US stocks, synthetic snapshot | 44 s from queued to completed |
| Provider cache and rate limits | `tests/unit/test_provider_cache.py` | 10 tests: TTL, backoff on each provider's rate-limit wording, stale copy served as last resort |

## Forecasting (measured)

`make forecast-study`, 21 minutes. 24 stocks, 36 monthly forecast dates in a locked test period (November 2023 to November 2026), 864 forecasts per model and horizon, no failed fits. Details: [docs/forecast_study.md](docs/forecast_study.md).

**Return models: none beats naive.** MASE, lower is better; p-values are Diebold-Mariano against naive, Holm-corrected over 12 tests.

| Model | h=1 | h=5 | h=10 | h=20 | Beats naive? |
|---|---|---|---|---|---|
| naive | 1.023 | 2.458 | 3.560 | 5.068 | |
| arima | 1.041 | 2.460 | 3.564 | 5.008 | No (p = 0.09, 1.00, 1.00, 1.00; worse at h=1) |
| cnn_lstm | 1.021 | 2.432 | 3.538 | 4.975 | No (p = 1.00, 0.58, 1.00, 0.84) |
| gnn_lstm | 1.019 | 2.437 | 3.541 | 4.978 | No (p = 1.00, 1.00, 1.00, 0.88) |

The networks' small lead is market drift: their directional accuracy equals "always up" on the same days, and they rank stocks by volatility (rank correlation 0.96 to 1.00).

**Volatility models: ahead, not proven.** QLIKE, lower is better. All 32 comparisons with a baseline favour the ARCH-family model; the smallest Holm p is 0.18.

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| rolling_std | 1.811 | 1.916 | 1.926 | 1.894 |
| ewma | 1.776 | 1.912 | 1.937 | 1.916 |
| arch | 1.764 | 1.847 | 1.885 | 1.891 |
| garch | 1.743 | 1.825 | 1.855 | 1.846 |
| egarch | 1.741 | 1.813 | 1.858 | 1.839 |
| gjr_garch | 1.761 | 1.818 | 1.857 | 1.846 |

**Monte Carlo:** 95% VaR breached 4.5% to 6.4% of the time. At 99%, `mc_gbm` was breached 2.1% to 2.7% past one session (Kupiec p ≤ 0.005).

## Portfolio VaR and breach model (measured)

`make var-study`, 5.1 minutes. Ten portfolios, daily, January 2020 to December 2026. Details: [docs/var_study.md](docs/var_study.md).

| Method | 99% VaR breach rate (target 1%) | Failed Kupiec / Christoffersen, of 10 | 99.9% (target 0.1%) |
|---|---|---|---|
| EWMA, normal tail | 2.08% | 10 / 10 | 0.74% |
| Historical simulation | 0.88% | 0 / 5 | 0.35% |
| Filtered historical | 1.00% | 0 / 0 | 0.24% |
| Filtered historical + EVT | 0.98% | 0 / 0 | 0.20% |
| GARCH + EVT | 0.86% | 1 / 0 | 0.21% |

**Breach model (a loss over 2% tomorrow, now with VIX, India VIX and crude oil): doesn't beat volatility alone** on Brier score in any of five comparisons (smallest Holm p 0.24). On AUC it does in one (US, 2%: 0.76 against 0.35, Holm p = 0.01), on nine breaches, four of them from the April 2025 sell-off. In India it had too few breaches to train until May 2025.

## Market-implied volatility (measured)

`make implied-vol`. VIX and India VIX against the models' 21-session forecasts for the S&P 500 and NIFTY 50; non-overlapping windows, 2020 to 2026. QLIKE, lower is better. Details: [docs/implied_vol_study.md](docs/implied_vol_study.md).

| Forecast | US (82 windows) | India (80 windows) |
|---|---|---|
| Implied volatility | -2.497 | -2.669 |
| GARCH | -2.534 | -2.640 |
| GJR-GARCH | -2.537 | -2.643 |
| EGARCH | -2.453 | -2.623 |
| EWMA | -2.362 | -2.603 |
| Rolling std | -2.038 | -2.465 |

Implied volatility and GARCH are about equally good; no difference is significant (smallest Holm p 0.33). VIX averaged 3.9 points above what followed, India VIX 2.3.

## Portfolio strategies and RL (measured)

`make backtest`. Locked test period, 15 bps costs, Sharpe over a risk-free rate of 4% (US) and 6.5% (India). Details: [docs/quant_report.md](docs/quant_report.md).

| Strategy | US Sharpe | US minus equal weight [95% CI] | India Sharpe | India minus equal weight [95% CI] |
|---|---|---|---|---|
| Equal weight | 1.28 | | 0.27 | |
| Max-Sharpe, GNN-LSTM | 1.31 | +0.03 [-0.65, +0.67] | -0.11 | -0.37 [-0.76, +0.01] |
| Max-Sharpe, CNN-LSTM | 1.29 | +0.01 [-0.66, +0.67] | -0.07 | -0.34 [-0.72, +0.05] |
| Risk parity | 1.27 | -0.01 [-0.30, +0.34] | 0.17 | -0.10 [-0.21, +0.02] |
| PPO (median of 5 seeds) | 1.22 | -0.06 [-0.13, +0.01] | 0.01 | -0.26 [-0.68, +0.16] |
| Buy and hold | 1.09 | -0.19 [-0.49, +0.03] | 0.24 | -0.02 [-0.13, +0.08] |
| Minimum variance | 1.07 | -0.20 [-0.93, +0.53] | -0.13 | -0.39 [-0.74, -0.02] |
| DQN (median of 5 seeds) | 0.79 | -0.48 [-1.32, +0.22] | -0.27 | -0.54 [-1.73, +0.62] |
| Max-Sharpe, momentum | 0.71 | -0.56 [-1.33, +0.11] | -0.01 | -0.27 [-0.82, +0.26] |
| Minimum CVaR | 0.61 | -0.67 [-1.53, +0.15] | 0.17 | -0.10 [-0.65, +0.50] |
| Max-Sharpe, ARIMA | 0.30 | -0.97 [-1.66, -0.40] | 0.13 | -0.14 [-0.52, +0.27] |

No deflated Sharpe ratio (19 trials) reaches 0.95; the highest is 0.87. RL training took 25 to 44 seconds per seed.

## GenAI (R3), 6 December except retrieval

| What | Result |
|---|---|
| Prompts versioned in `prompts/*.v1.txt`; version written to every call-log line | measured by `test_every_prompt_file_loads_and_is_tagged_with_its_version` |
| Per-call tokens, latency and cost; temperature-0 response cache | measured by tests: the second identical call is served from cache with `cached: true` and cost 0 |
| RAG gold set | `evals/rag_gold.jsonl`: 30 questions (22 answerable, 8 not), generated from one offline run's stored facts. **0 of 30 human-checked so far** |
| Retrieval recall@8 | `EMBEDDING_PROVIDER=hash python evals/rag_eval.py`: **81.8%** (18 of 22) with the offline hash embedder. It was 90.9% before the model change, probably because each stock now has more stored facts competing for the top 8 |
| Groundedness, correct refusals, wrong-number rate | **implemented, not run.** Needs an LLM; `evals/run_llm_evals.ps1` runs it against local Ollama |
| News sentiment on 150 headlines | **implemented, not run.** `evals/sentiment_prelabel.py` and `sentiment_agreement.py`; needs Ollama plus your labels |

## Agentic (R4), agent eval on the real snapshot (measured)

`python evals/agent_eval.py --snapshot real`: 20 scripted runs of the real LangGraph graph with faults injected (missing data, provider down, LLM down or refused or out of budget, all stocks failing screening, conflicting forecasts, a stuck node, an impossible weight cap, bad input).

| Measure | Result |
|---|---|
| Completed without crashing | 20 of 20 |
| Took the right branch | 20 of 20 |
| Clear user-facing message | 20 of 20 |
| Nodes per run (mean) | 8.89 |
| Seconds per run (median) | 21.8 |
| Chat tool selection, keyword router (20 questions) | **95%**. The first run scored 85%; two bugs it exposed were fixed and the same 20 questions re-run, so treat 95% as optimistic |
| Chat with the LLM router | not measured (needs an LLM) |

The first full eval pass (synthetic data) failed one scenario. A stock with every fundamental ratio missing still passes screening on RSI alone, because "no data" isn't treated as "failed". That's by design, and the critic's high-severity "incomplete data" objection is the safeguard. The scenario now checks for that objection.

## FDE (R5)

| What | Result |
|---|---|
| Weekly note for the fictional customer | `DEMO_MODE=true python scripts/weekly_report.py customers/sample-advisory/customer.toml`: **67 s** for 14 stocks across 2 markets, with the draft portfolio against current holdings and turnover |
| Per-customer config, holdings CSV | `tests/unit/test_customer_config.py`, 5 tests |
| Time saved | Assumption, **not measured**: if the manual weekly version takes an analyst 10 minutes per stock, 14 stocks is about 2 h 20 min against about 1 minute to generate plus reading time. The firm should replace my 10 minutes with its own stopwatch figure (`docs/DISCOVERY.md`) |
| Onboarding under 15 minutes | not timed with a real person |

## Stock selector backtest (measured)

`python -m research.portfolio_backtest`. Monthly rebalancing from 2019-07 to 2026-12, a one-session lag, drifting weights, 15 bps costs, Sharpe over the same risk-free rates, 95% block-bootstrap CIs.

| | US selector | SPY | US equal weight | India selector | NIFTY 50 (price) | India equal weight |
|---|---|---|---|---|---|---|
| CAGR | 11.6% | 14.5% | 18.6% | 12.3% | 11.2% | 16.7% |
| Sharpe [95% CI] | 0.49 [-0.14, 1.20] | 0.58 | 0.78 | 0.39 [-0.37, 1.17] | 0.32 | 0.65 |
| Max drawdown | -30.0% | -33.7% | -35.2% | -27.8% | -38.4% | -32.8% |
| Monthly turnover | 38.7% | | 2.9% | 28.8% | | 2.5% |

- Sharpe differences against the market: US -0.09 [-0.67, +0.45], India +0.07 [-0.56, +0.60].
- Against equal weight: US -0.29 [-0.90, +0.20], India -0.26 [-0.86, +0.21].
- Deflated Sharpe of the best of 6 variants: 0.83 (US), 0.86 (India).

## Not verified

- A live PostgreSQL/TimescaleDB, Qdrant server or Ollama. They're tested through SQLite, embedded Qdrant and mocked HTTP. The 3 integration tests weren't run.
- Any live LLM answer, from any provider.
- Finnhub and Alpha Vantage live calls.
- The Docker image build and the GitHub Actions workflows. They run on the first push.
- The Hugging Face Space. It's deployed by you.
- The RAG gold set: no item has been reviewed by a person yet.
- Windows. Everything here ran on Linux.
- Single-stock option chains. `scripts/option_chain_check.py` compares them with GARCH, but it needs Yahoo, which the workspace can't reach.
- Forecast tool latency and the API load test since the model change.
