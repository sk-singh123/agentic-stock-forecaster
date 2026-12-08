# Resume bullets

Every number here is in [RESULTS.md](RESULTS.md). Change the wording to fit the job post, but keep the numbers as they are.

## SDE

Title: **Agentic Stock Forecaster: FastAPI service over a LangGraph analysis pipeline (Python, SQLAlchemy, Alembic, Docker)**

- Built a FastAPI service that queues LangGraph analysis runs in a bounded worker pool, stores them behind one repository layer with Alembic migrations, and enforces API keys and per-client rate limits; 12 contract tests cover the 401, 409, 422 and 429 paths.
- Load-tested repeated runs with Locust at 50 concurrent users on one worker and 2 vCPU: 295 req/s, p95 110 ms, 0 failures across 17,727 requests.
- Added a TTL cache that paces Yahoo, Finnhub and Alpha Vantage and falls back to the last good response on rate limits; the CI pipeline runs ruff and 700+ tests.

## AI/ML

Title: **Agentic Stock Forecaster: walk-forward evaluation of CNN-LSTM, GNN-LSTM and ARIMA against a naive baseline**

- Built CNN-LSTM and graph (GNN-LSTM) forecasters in PyTorch, trained across 12-stock panels with purged, embargoed validation, and tested them with ARIMA on 24 US and NSE stocks over a locked 36-month period; none beat the naive baseline after Holm-corrected Diebold-Mariano tests.
- Diagnosed the networks' apparent 1–2% edge as market drift: their forecasts ranked stocks by volatility (rank correlation 0.96–1.00) and their hit rate equalled "always up" on the same days.
- Trained a LightGBM model of large-loss probability with isotonic calibration and SHAP, and showed with bootstrap intervals that its probabilities were no more accurate than volatility alone.

## GenAI

Title: **Agentic Stock Forecaster: provider-agnostic LLM layer and grounded RAG explainer**

- Built one LLM client for Ollama, Groq and Gemini over plain HTTP with JSON mode, retries, 30 s timeouts, prompt-injection fencing and PII masking; with the LLM off or failing, runs still finish and name the step they skipped.
- Moved prompts into versioned files, logged tokens, latency and cost on every call, and cached identical answers; on a 30-question RAG gold set, offline retrieval found the right fact for all 22 answerable questions.

This role is weaker for now: the groundedness, refusal and wrong-number rates of the answers haven't been measured, because no live LLM was available. Run `evals/run_llm_evals.ps1` against Ollama and add a third bullet with those numbers.

## Agentic AI

Title: **Agentic Stock Forecaster: traced, budgeted LangGraph agent with human approval and tool-calling chat**

- Built a 12-node LangGraph agent with 2 conditional branches that writes a JSON trace of every run (node inputs and outputs, latency, LLM calls, cost), enforces per-node time limits, retries transient failures and caps LLM calls per run.
- Designed an eval of 20 fault scenarios (provider down, LLM refused or out of budget, missing data, stuck node, every stock failing screening); the agent completed, took the expected branch and showed a clear message in 20 of 20.
- Added a human approval gate before any portfolio is labelled "recommended", and a chat mode that answers follow-ups by calling one typed tool; it chose the right tool for 19 of 20 questions after I fixed two bugs the eval exposed.

## FDE

Title: **Agentic Stock Forecaster: weekly research notes for a wealth-advisory desk, configured per customer**

- Turned the agent into a per-customer setup: a TOML file for markets, universe, benchmark, weight cap and risk preference, plus a holdings import that reads the firm's own CSV column names, so onboarding needs no code change.
- Built a weekly note comparing the draft portfolio with current holdings and turnover; it covers 14 NSE and US stocks in 67 s and is scheduled in GitHub Actions.
- Wrote discovery, runbook and onboarding guides covering provider outages, key rotation and NSE calendar updates, with an approval step that keeps the output research, not advice.

This role is moderate: the customer is fictional, and the time saved rests on an assumption, not a firm's measured baseline.

## Quant

Title: **Agentic Stock Forecaster: volatility, VaR and portfolio research on US and NSE equities**

- Built a portfolio VaR engine (EWMA-filtered historical simulation with an extreme-value tail) and backtested it daily over 2020–2026 with Kupiec and Christoffersen tests: the 99% VaR was breached on 0.98% of days and passed on all ten portfolios, against 2.08% for a normal-tail VaR.
- Compared ARCH, GARCH, EGARCH and GJR-GARCH with rolling and EWMA volatility on QLIKE; they had lower error in all 32 comparisons, and I reported that none was significant after Holm.
- Tested mean-variance with Ledoit-Wolf shrinkage, minimum CVaR, PPO and DQN on a locked three-year period after costs, with deflated Sharpe ratios over 31 trials; none beat equal weight.

## Strongest and weakest fit

Strongest for **Agentic AI** and **Quant**: both have measured, reproducible evidence, and the Quant work includes honest negative results that hold up under questioning. Weakest for **GenAI** until the live LLM evals are run.
