# Results

Every number in this repository's README, reports and resume notes comes from this file. Each comes from a command run on **5–6 December 2026** in a cloud workspace: Linux x86_64, 2 vCPU, Python 3.12.13, packages from `requirements-lock.txt`, unless a line says otherwise. Market data is the bundled snapshot `data/snapshots/2026-12-04` (yfinance 1.5.1, made on 6 Dec 2026, file hashes in its manifest). The labels are **measured**, **implemented, not run** and **not verified**.

## Tests and code quality (measured)

| Check | Command | Result |
|---|---|---|
| Suite before this upgrade | `pytest -q` | 458 passed, 2 skipped, 49.15 s |
| Suite after | `LLM_PROVIDER=none pytest -q --cov=.` | **550 passed, 2 skipped**, 3 integration tests deselected; 107.56 s with coverage |
| Suite with Torch, NeuralForecast and torch-geometric installed (at the R3/R4 commit, 547 tests then) | `pytest -q` | 547 passed, **0 skipped**, 226.72 s |
| Coverage | `pytest --cov=.` | 68% of 7,665 statements overall; **90%** of the 5,589 statements in library modules (excluding `scripts/`, `evals/`, `research/`) |
| Lint | `ruff check .` | clean |
| Migrations match models | `tests/unit/test_migrations.py` (`alembic check`) | passes; upgrade and downgrade both work |

The 2 skips need Torch and torch-geometric, which are in `requirements.txt`, not the light install. The 3 deselected tests need a live PostgreSQL, Qdrant and Ollama.

## MUST items

| Item | Evidence | Result |
|---|---|---|
| NSE calendar past 2026 | `tests/unit/test_unified_workflow.py::test_india_forecast_into_2027_falls_back_to_weekdays_with_warning` and 3 more | measured: 2027 India dates are weekdays, with the warning "NSE holidays are only verified through 2026"; NYSE 2027 holidays come from rules, with no warning. `pandas-market-calendars` 5.4.0 and 5.7.0 both stop NSE holidays at 2026, and NSE hadn't published 2027's list (Choice India, 16 Nov 2026) |
| LLM switch `ollama` / `groq` / `gemini` / `none` | `tests/unit/test_llm_client.py` (14 tests) | measured with mocked HTTP: JSON mode, bearer key, retry on 429/5xx, no retry on 401, a 30 s timeout, PII masking, untrusted-text fencing. **Groq and Gemini were not called live** (not reachable from the workspace, no key given) |
| Demo run, `LLM_PROVIDER=none`, real snapshot | `python scripts/demo_smoke.py --country US` and `--country India` | measured, both completed with no errors. US: 5 stocks (KO, CVX, JNJ, AAPL, MRK), max weight 24.3%, 5 of 5 models fitted for each, forecasts in 6.5 s. India: 5 stocks, max weight 25.0%, forecasts in 6.5 s. Ask and news sentiment marked skipped with the reason. Yahoo returned no headlines for the five Indian picks |
| Light-mode container | clean venv from `requirements-lock.txt`, Dockerfile environment, non-root user | measured in emulation: `/_stcore/health` returns HTTP 200 `ok` within 3 s on port 7860. **The Docker image itself was not built here** (Docker Hub blocked in the workspace); the CI `docker` job builds it and checks uid 1000. In my emulation the user's uid was 30033 |
| CI | `.github/workflows/ci.yml` | implemented, not run: lint, tests with coverage, a demo E2E, Docker build and health, `detect-secrets`, and a weekly live-provider check (Mondays 03:17 UTC). It runs on the first push |

## SDE (R1)

| What | Command | Result |
|---|---|---|
| API contract | `pytest tests/unit/test_api.py` | 12 tests: lifecycle, reuse of identical runs, 422 validation, 401 auth, 429 with Retry-After, 409 approval refusal, crash recorded, OpenAPI lists all 6 endpoints |
| Load test, cached runs | `locust -f loadtests/locustfile.py -u 50 -r 10 -t 60s`, 1 uvicorn worker, SQLite, Locust on the same 2-vCPU machine | **20,804 requests, 0 failures, 346.7 req/s; p50 10 ms, p95 38 ms, p99 110 ms.** Reused `POST /v1/runs`: p50 11 ms, p95 41 ms |
| A fresh agent run through the API | `POST /v1/runs` with 6 US stocks, synthetic snapshot | 44 s from queued to completed |
| Provider cache and rate limits | `tests/unit/test_provider_cache.py` | 10 tests: TTL, backoff on each provider's rate-limit wording, stale copy served as last resort |

## AI/ML (R2), forecast study (measured)

`python -m research.forecast_study --nhits --origins 24 --per-country 12`, then `python -m research.forecast_summary --mlflow`. 24 stocks, 24 monthly origins, the same 750-session window for every model, 576 scored pairs per horizon.

| Model | MASE h=1 | h=5 | h=10 | h=20 | MAPE h=10 |
|---|---|---|---|---|---|
| naive | 1.253 | 3.145 | 4.448 | 6.364 | 3.98% |
| drift | 1.251 | 3.153 | 4.493 | 6.361 | 4.03% |
| theta | 1.258 | 3.150 | 4.460 | 6.327 | 4.00% |
| arima | 1.266 | 3.160 | 4.451 | 6.377 | 3.99% |
| ets | 1.262 | 3.160 | 4.515 | 6.481 | 4.04% |
| lag_ridge | 1.267 | 3.194 | 4.540 | 6.440 | 4.07% |
| nhits | 1.379 | 4.144 | 5.951 | 8.223 | 5.40% |

- No statistical model differs from naive after Holm (panel Diebold-Mariano; the smallest adjusted p is 0.69).
- NHITS is significantly worse at every horizon (Holm p < 0.01). It has an upward bias: +1.78% forecast against +0.93% realised over 20 sessions.
- NHITS training: 48 global fits, 24.6 s mean on CPU. Per-stock wrapper: 7.6–9.0 s per fit, prediction p50 8 ms. The `forecast` tool serves naive, drift and Theta: p50 539 ms, p95 728 ms over 20 calls.
- 7 runs are logged to MLflow (`mlruns.db`).

Details: `docs/forecast_study.md`, `docs/MODEL_CARD.md`.

## GenAI (R3)

| What | Result |
|---|---|
| Prompts versioned in `prompts/*.v1.txt`; version written to every call-log line | measured by `test_every_prompt_file_loads_and_is_tagged_with_its_version` |
| Per-call tokens, latency and cost; temperature-0 response cache | measured by tests: the second identical call is served from cache with `cached: true` and cost 0 |
| RAG gold set | `evals/rag_gold.jsonl`: 30 questions (22 answerable, 8 not), generated from one offline run's stored facts. **0 of 30 human-checked so far** |
| Retrieval recall@8 | `EMBEDDING_PROVIDER=hash python evals/rag_eval.py`: **90.9%** (20 of 22) with the offline hash embedder |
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
| Seconds per run (median) | 21.7 |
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

## Quant (R6), walk-forward backtest (measured)

`python -m research.portfolio_backtest`, 112 s. Monthly rebalancing from 2019-07 to 2026-12, a one-session lag, drifting weights, 10 bps commission plus 5 bps slippage, a zero risk-free rate, 95% block-bootstrap CIs.

| | US selector | SPY | US equal weight | India selector | NIFTY 50 (price) | India equal weight |
|---|---|---|---|---|---|---|
| CAGR | 11.6% | 14.5% | 18.6% | 12.3% | 11.2% | 16.7% |
| Sharpe [95% CI] | 0.72 [0.07, 1.47] | 0.79 | 1.00 | 0.78 [0.02, 1.59] | 0.69 | 1.06 |
| Max drawdown | -30.0% | -33.7% | -35.2% | -27.8% | -38.4% | -32.8% |
| Monthly turnover | 38.7% | | 2.9% | 28.8% | | 2.5% |

- Sharpe differences against the market: US -0.07 [-0.65, +0.49], India +0.08 [-0.55, +0.61].
- Against equal weight: US -0.27 [-0.89, +0.23], India -0.29 [-0.89, +0.19].
- Deflated Sharpe of the best of 6 variants: 0.95 (US), 0.98 (India). These test against zero, not against a benchmark.

Full tables and caveats: `docs/quant_report.md`, `notebooks/research_report.ipynb`.

## Not verified

- A live PostgreSQL/TimescaleDB, Qdrant server or Ollama. They're tested through SQLite, embedded Qdrant and mocked HTTP. The 3 integration tests weren't run.
- Any live LLM answer, from any provider.
- Finnhub and Alpha Vantage live calls.
- The Docker image build and the GitHub Actions workflows. They run on the first push.
- The Hugging Face Space. It's deployed by you.
- The RAG gold set: no item has been reviewed by a person yet.
