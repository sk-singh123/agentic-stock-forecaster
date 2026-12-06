# Resume bullets

Every number here is in [RESULTS.md](RESULTS.md). Change the wording to fit the job post, but keep the numbers as they are.

## SDE

Title: **Agentic Stock Forecaster: FastAPI service over a LangGraph analysis pipeline (Python, SQLAlchemy, Alembic, Docker)**

- Built a FastAPI service that queues LangGraph analysis runs in a bounded worker pool, stores them behind one repository layer with Alembic migrations, and enforces API keys and per-client rate limits; 12 contract tests cover the 401, 409, 422 and 429 paths.
- Load-tested repeated runs with Locust at 50 concurrent users on one worker and 2 vCPU: 346.7 req/s, p95 38 ms, 0 failures across 20,804 requests.
- Added a TTL cache that paces Yahoo, Finnhub and Alpha Vantage and falls back to the last good response on rate limits; the CI pipeline runs ruff and 550 tests at 90% library coverage.

## AI/ML

Title: **Agentic Stock Forecaster: rolling-origin evaluation of 7 forecasting models, including NHITS**

- Compared ARIMA, ETS, Theta, lag-ridge, drift, naive and NHITS on 24 US and NSE stocks over 24 monthly origins and 4 horizons with identical training windows; none beat the naive baseline after Holm-corrected Diebold-Mariano tests.
- Trained NHITS on CPU with NeuralForecast and tracked every run in MLflow; measured it 34% worse than naive at 10 days (MASE 5.95 vs 4.45) and traced the gap to an upward bias (+1.78% forecast vs +0.93% realised).
- Broke errors down by sector and volatility regime with origin-clustered bootstrap CIs, wrote a model card, and served the chosen models through a forecast tool at p50 539 ms.

## GenAI

Title: **Agentic Stock Forecaster: provider-agnostic LLM layer and grounded RAG explainer**

- Built one LLM client for Ollama, Groq and Gemini over plain HTTP with JSON mode, retries, 30 s timeouts, prompt-injection fencing and PII masking; with the LLM off or failing, runs still finish and name the step they skipped.
- Moved prompts into versioned files, logged tokens, latency and cost on every call, and cached identical answers; on a 30-question RAG gold set, retrieval recall@8 was 90.9% with offline embeddings.

This role is weaker for now: the groundedness, refusal and wrong-number rates of the answers haven't been measured, because no live LLM was available. Run `evals/run_llm_evals.ps1` against Ollama and add a third bullet with those numbers.

## Agentic AI

Title: **Agentic Stock Forecaster: traced, budgeted LangGraph agent with human approval and tool-calling chat**

- Built a 12-node LangGraph agent with 2 conditional branches that writes a JSON trace of every run (node inputs and outputs, latency, LLM calls, cost), enforces per-node time limits, retries transient failures and caps LLM calls per run.
- Designed an eval of 20 fault scenarios (provider down, LLM refused or out of budget, missing data, stuck node, every stock failing screening); the agent completed, took the expected branch and showed a clear message in 20 of 20.
- Added a human approval gate before any portfolio is labelled "recommended", and a chat mode that answers follow-ups by calling one typed tool; it chose the right tool for 19 of 20 questions after I fixed two bugs the eval exposed.

## FDE

Title: **Agentic Stock Forecaster: weekly research notes for a wealth-advisory desk, configured per customer**

- Turned the agent into a per-customer setup: a TOML file for markets, universe, benchmark, weight cap and risk preference, plus a holdings import that reads the firm's own CSV column names, so onboarding needs no code change.
- Built a weekly note that sets the draft portfolio against current holdings and turnover; it covers 14 NSE and US stocks in 67 s and is scheduled in GitHub Actions.
- Wrote discovery, runbook and onboarding guides covering provider outages, key rotation and NSE calendar updates, with an approval step that keeps the output research, not advice.

This role is moderate: the customer is fictional, and the time saved rests on an assumption, not a firm's measured baseline.

## Quant

Title: **Agentic Stock Forecaster: walk-forward backtest and forecast significance study on US and NSE equities**

- Built a walk-forward backtest of the app's stock selector with monthly rebalancing, data cut before each decision, a 1-day execution lag, drifting weights and 15 bps costs, on 2019–2026 US and NSE data against SPY, NIFTY 50 and equal weight.
- Reported CAGR, Sharpe, Sortino, Calmar, drawdown, VaR/CVaR and turnover with block-bootstrap 95% CIs and a Deflated Sharpe over 6 variants; Sharpe was 0.72 vs 0.79 for SPY and 0.78 vs 0.69 for NIFTY, with no difference outside its CI.
- Tested 7 forecasting models with Diebold-Mariano and Holm over 576 forecasts per horizon and found none beat a random walk; froze a hashed data snapshot so every figure reproduces.

## Strongest and weakest fit

Strongest for **Agentic AI** and **Quant**: both have measured, reproducible evidence, and the Quant work includes honest negative results that hold up under questioning. Weakest for **GenAI** until the live LLM evals are run.
