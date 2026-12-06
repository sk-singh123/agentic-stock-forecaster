---
title: Agentic Stock Forecaster
sdk: docker
app_port: 7860
pinned: false
short_description: LangGraph agent that screens, forecasts and risk-checks stocks
---

# Agentic stock forecaster

This project is a research assistant for picking large-cap stocks in the US and India. A LangGraph agent screens a watchlist, measures risk and correlation, forecasts prices with seven models, argues against its own picks with a rule-based critic, and drafts a capped portfolio that a person has to approve. It's for analysts and students who want each number explained and every failure reported. It's not for anyone looking for a trading signal: the forecasts in this repo don't beat "tomorrow's price = today's price", and the measurements below show that.

Live demo: https://huggingface.co/spaces/sk-singh123/agentic-stock-forecaster (light mode, bundled data, no API keys).

Research and learning tool. Not investment advice.

## The problem

A small research desk rebuilds the same weekly evidence by hand: prices, ratios, volatility, drawdown, news, then a note for whoever decides. I wanted an agent that does the mechanical part, says plainly what it couldn't do (a provider down, an LLM off, a stock with no data), and never presents a portfolio as recommended until someone signs it off.

## How it works

```mermaid
flowchart LR
    subgraph Agent[LangGraph agent]
        D[data] --> S[screening]
        S -->|nothing passes| NC[no candidates]
        S --> C[correlation] --> G[graph] --> F[forecasting] --> R[risk] --> K[critic] --> P[portfolio draft]
        P --> RC{LLM and vector store up?}
        RC -->|yes| E[RAG explainer] --> Z[finalize]
        RC -->|no: skipped, with the reason| Z
    end
    UI[Streamlit dashboard] --- Agent
    API[FastAPI /v1/runs] --- Agent
    API --> AP[POST /approve: draft becomes recommended]
    Agent --- DB[(SQLite or TimescaleDB)]
    Agent --- LLM[LLM: ollama / groq / gemini / none]
    Agent --- VS[(Qdrant: embedded or server)]
    Agent --- SNAP[(bundled snapshot or Yahoo)]
```

- **Data:** Yahoo prices, plus SEC EDGAR, Alpha Vantage and Finnhub in the full stack. Light mode reads a frozen snapshot (`data/snapshots/2026-12-04`: 76 symbols, 2018 to 2026).
- **Screening:** 11 financial ratios plus RSI, with a plain reason for every fail.
- **Forecasting:** naive, drift, Theta, ARIMA, damped ETS, lag-ridge, an ensemble and an optional NHITS. Each stock's model is picked on held-out data.
- **Risk:** volatility, drawdown, VaR/CVaR, Sharpe and beta. Portfolio weights are capped (30% by default).
- **Critic:** rule-based. Every objection points at a stored number, for example "the predicted move is smaller than this model's own backtested error".
- **LLM steps:** news sentiment and the grounded explainer. Both use strict JSON or grounded prompts, fence untrusted text and mask emails and phone numbers. With `LLM_PROVIDER=none` they're skipped and marked, and the run still finishes.
- **Every run** writes a JSON trace (each node's inputs and outputs, latency, LLM calls and cost). It has per-node time limits, one retry for transient errors and an LLM call budget.

Design choices and the reasons for them are in `docs/adr/` (LangGraph over a hand-written pipeline, SQLite in light mode, one HTTP client for every LLM) and `docs/DESIGN_HISTORY.md`.

## What I measured

All numbers come from [RESULTS.md](RESULTS.md), which records the command, date and environment for each.

| What | Result |
|---|---|
| Tests | 550 passed, 2 skipped (Torch-only); 90% coverage of library modules |
| Forecasts: best model against naive, 10 sessions ahead, 24 stocks × 24 monthly origins | MASE 4.451 (ARIMA) against 4.448 (naive); no model differs from naive after Holm |
| NHITS, same protocol | MASE 5.951, significantly worse than naive at every horizon |
| Selector backtest, 2019–2026, after costs, Sharpe | US 0.72 against SPY 0.79 and equal weight 1.00; India 0.78 against NIFTY 0.69 and equal weight 1.06; every difference inside its 95% CI |
| Selector max drawdown against the market | US -30.0% against -33.7%; India -27.8% against -38.4% |
| Agent eval: 20 fault scenarios (provider down, LLM down, missing data, all fail screening, stuck node) | 20/20 completed, right branch and clear message |
| Chat follow-ups, tool chosen correctly (keyword router) | 19 of 20 (17 before I fixed two bugs this set exposed) |
| API load test, cached runs (50 users, 1 worker, 2 vCPU) | 346.7 req/s, p95 38 ms, 0 failures |
| RAG retrieval recall@8 (30-question gold set, offline embedder) | 90.9% |

## What I learned

- **The honest baseline is hard to beat.** I expected at least ARIMA or Theta to edge out naive on 10-day forecasts. Across 576 forecasts per horizon every statistical model is within about 2% of it, and the statistics say the differences are noise. NHITS trended where prices didn't: it forecast a 1.78% rise over 20 days on average, while prices actually rose 0.93%.
- **The selector's real value is lower risk, not higher return.** Its drawdowns were smaller than the market's in both countries. It didn't beat simply holding the whole list equally, and it traded 11 to 13 times as much.
- **Evals find bugs that unit tests don't.** The agent eval caught chat mode picking a tool from the text of its own error message, and showed that a stock with no fundamentals passes screening on RSI alone. Building the weekly report showed rupee prices printed with "$".

## Run it in 2 minutes

Light mode needs no keys, database or model server:

```bash
pip install -r requirements-lock.txt
make demo                 # dashboard on http://localhost:7860
make api                  # REST API on http://localhost:8000/docs
```

With Docker:

```bash
docker compose up                   # light mode, same as the Space, on :7860
docker compose --profile full up    # TimescaleDB + Qdrant + Ollama + app on :8501
```

Then, in the dashboard: Stock Selection, choose a market, click Select and Analyze, then open Forecasting, Risk and Critics. Through the API:

```bash
curl -X POST localhost:8000/v1/runs -H "content-type: application/json" \
  -d '{"universe":["TCS.NS","INFY.NS","HDFCBANK.NS","ITC.NS"],"start_date":"2023-01-01","end_date":"2026-12-04","max_weight":0.35}'
curl localhost:8000/v1/runs/<run_id>          # draft portfolio, critic notes, skipped steps
curl localhost:8000/v1/runs/<run_id>/trace    # every node, latency, LLM calls
```

## Configuration

Everything is an environment variable; `.env.example` lists them all with placeholders. The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `DEMO_MODE` | `false` | `true` uses the bundled snapshot for prices, fundamentals and news |
| `LLM_PROVIDER` | `ollama` | `ollama`, `groq`, `gemini` or `none` |
| `GROQ_API_KEY` / `GEMINI_API_KEY` | empty | needed for those providers |
| `DATABASE_URL` | empty (PostgreSQL) | e.g. `sqlite:///data/runs/app.db` |
| `QDRANT_MODE` | `server` | `local` (embedded) or `off` |
| `EMBEDDING_PROVIDER` | `ollama` | `hash` works offline (lexical, not semantic) |
| `API_KEYS` | empty | comma-separated keys for the REST API |

A new customer setup is a folder under `customers/` with no code change (`docs/ONBOARDING.md`).

## Tests and reproducing the numbers

```bash
pip install -r requirements-dev.txt
make test        # unit and end-to-end tests with coverage
make study       # forecast study (needs requirements.txt for NHITS)
make backtest    # walk-forward portfolio backtest
make evals       # agent eval, RAG gold set, retrieval eval
```

`evals/run_llm_evals.ps1` runs the evals that need a real LLM against a local Ollama.

## Limitations

- **No live service checks in this upgrade.** I didn't test against a live PostgreSQL, Qdrant or Ollama, or call Groq or Gemini. Those paths are covered with SQLite, embedded Qdrant and mocked HTTP.
- **No LLM answer-quality numbers yet.** The RAG gold set (30 questions) hasn't been reviewed by a person, and its groundedness and refusal rates haven't been measured.
- **Company ratios aren't point-in-time.** They're the provider's current values, so the fundamental screen isn't backtested.
- **Survivorship bias.** Backtests use today's large caps applied back to 2019. That flatters equal weight most, so none of the CAGRs are achievable figures.
- **Zero risk-free rate.** Sharpe ratios use 0%. India's benchmark is a price index, so it misses dividends.
- **NSE holidays stop at 2026.** India forecast dates in 2027 are weekdays, with a warning, until NSE publishes its list and the calendar package picks it up.
- **The free Space forgets.** It sleeps when idle and wipes stored runs and approvals; the bundled data stays.
- **Thin Indian news.** Yahoo has little news for Indian stocks, so sentiment mostly has nothing to score there.

## Licence

MIT. See [LICENSE](LICENSE). Market data from Yahoo Finance is for personal and research use under Yahoo's terms. It isn't covered by this licence.
