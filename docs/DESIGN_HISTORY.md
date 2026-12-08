# Design history

This file replaces the old `phases.md` and `docs/PHASES.md` build logs. I kept the decisions and the bugs that taught me something, and dropped the phase-by-phase status tables.

## How the project grew

I built the first version at IIT Ropar between February and April 2026, in roughly this order: data collection, financial statements, ratios, technical indicators, screening, correlation, the stock graph, forecasting, risk, RAG, the LangGraph agent, the Streamlit dashboard, tests and Docker. In August 2026 I added portfolio construction, a walk-forward backtest, multi-currency portfolios and CI. In September 2026 I merged the separate dashboard pages into one workflow and re-verified everything (`docs/VERIFICATION.md`). The December 2026 production upgrade is described in `RESULTS.md`.

## Decisions I'd make again

- **Rule-based critic, not another LLM call.** An LLM asked to "find the bear case" always produces something, whether or not the numbers support it. Every objection the critic raises is a check against a number the pipeline already computed: backtested MAE, a stored risk metric, screening completeness or sentiment.
- **ARIMA differencing from an ADF test.** I don't assume d = 1. The order comes from AIC after that.
- **Fit in parallel, write sequentially.** Models fit in a thread pool, but every database write happens afterwards on one thread, because a SQLAlchemy session isn't thread-safe. I found this as a real bug before fixing it.
- **Network I/O separated from transformation in every collector.** That's why the unit suite runs with no network at all.
- **Expected returns compounded, not scaled.** The portfolio engine converts a 14-day forecast return to an annual rate by compounding. Covariance comes from realised returns only, never from forecasts.

## Bugs that taught me something

- **N+1 upserts everywhere.** Every collector and engine did one existence-check `SELECT` per row. Batching cut the 7-model × 14-day forecast suite from about 105 round trips per symbol to 2, and the 20-symbol correlation write from about 190 to 1. I kept plain ORM queries instead of Postgres `ON CONFLICT`, so the same code runs on SQLite in tests.
- **Five tests that never ran.** The first `ruff` pass found five test functions in `test_rag_documents.py` defined twice under the same name, so Python kept only the second of each pair. I renamed the one pair that tested different things and deleted the four true duplicates.
- **USD and INR in one covariance matrix.** Mixing them doesn't raise an error. It just leaves out currency risk. `portfolio/currency.py` converts INR prices to USD with stored `USDINR=X` rates first. On a synthetic AAPL + RELIANCE.NS pair, min-variance weights moved from 63.7%/36.3% to 65.9%/34.1% after conversion, so the fix changes real numbers. Expected returns still use local-currency forecasts, which assumes flat FX over the horizon.
- **A "dropped symbols" set that was always empty.** `dropna(how="any")` drops rows, not columns, so the set in `run_portfolio_backtest.py` could never contain anything. I removed it instead of patching it.

## Backtest scope, stated once

`portfolio/backtest.py` (August 2026) walks forward, decides weights only from data before each holding period and charges costs per unit of turnover. Its `max_sharpe` strategy uses trailing momentum as the expected return, not the project's forecasting models, because retraining a neural model at every rebalance wasn't practical. A result that favours `max_sharpe` is evidence for mean-variance on momentum, not for the forecasters. On synthetic random-walk data, `max_sharpe` lost to equal weight (CAGR −6.0% vs +7.5%). That is the expected result when there is no momentum to find, and it shows the backtest isn't rigged in favour of the fancier method.
