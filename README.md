---
title: Agentic Stock Forecaster
sdk: docker
app_port: 7860
pinned: false
short_description: LangGraph agent that screens, forecasts and risk-checks stocks
---

# Agentic stock forecaster

**Can anything in a standard quant toolkit predict large-cap stocks well enough to act on?** This project tests thirteen forecasting models and eleven portfolio strategies on US and Indian stocks, with a locked three-year test period and corrections for multiple testing. A LangGraph agent then uses what held up: it screens stocks, measures risk, drafts a capped portfolio, argues against its own picks, and waits for a person to approve.

Live demo: https://huggingface.co/spaces/sk-singh123/agentic-stock-forecaster (light mode, bundled data, no API keys).

Research and learning tool. Not investment advice.

## What I found

| Question | Answer | Evidence |
|---|---|---|
| Can a model predict returns? | **No.** None beats "the price stays where it is", at any horizon. The neural networks only learned that prices drift up | [Forecast study](docs/forecast_study.md) |
| Can a model predict volatility? | **Probably.** GARCH-type models had lower error than simple averages in all 32 comparisons, but three years isn't enough to prove it | [Forecast study](docs/forecast_study.md) |
| Does the option market know more? | **Not clearly.** VIX and India VIX forecast volatility about as well as GARCH does, and run 2 to 4 points too high | [Implied volatility study](docs/implied_vol_study.md) |
| Can we bound tomorrow's loss? | **Yes.** The 99% VaR was breached on 0.98% of days, and passed every coverage test. The textbook normal version was breached twice as often as it should be | [VaR study](docs/var_study.md) |
| Can we see a large loss coming? | **No.** The probabilities are no more accurate than volatility alone gives | [VaR study](docs/var_study.md) |
| Does any strategy beat equal weight? | **No.** Not mean-variance, not minimum CVaR, not PPO or DQN, after costs | [Portfolio report](docs/quant_report.md) |

The pattern: **risk can be forecast, returns can't** (at least not with these models on daily data). Everything is in [RESULTS.md](RESULTS.md), and every number reproduces from the bundled data.

## The models

| Forecasts | Models |
|---|---|
| Return | naive (the benchmark), ARIMA, CNN-LSTM, GNN-LSTM |
| Volatility | ARCH, GARCH, EGARCH, GJR-GARCH, against rolling std and EWMA |
| Distribution | Monte Carlo: geometric Brownian motion, GARCH shocks, block bootstrap |
| Portfolio risk | EWMA + extreme value VaR; gradient-boosted chance of a large loss |
| Weights, not prices | Mean-variance with Ledoit-Wolf, minimum CVaR, PPO and DQN agents |

Black-Scholes prices options on the volatility forecasts. [docs/MODELS.md](docs/MODELS.md) says what each model assumes and how it fails.

## How the agent works

```mermaid
flowchart LR
    subgraph Agent[LangGraph agent]
        D[data] --> S[screening]
        S -->|nothing passes| NC[no candidates]
        S --> C[correlation] --> G[graph] --> F[forecasting] --> P[portfolio draft] --> R[risk and VaR] --> K[critic]
        K --> RC{LLM and vector store up?}
        RC -->|yes| E[RAG explainer] --> Z[finalize]
        RC -->|no: skipped, with the reason| Z
    end
    UI[Streamlit dashboard] --- Agent
    API[FastAPI /v1/runs] --- Agent
    API --> AP[POST /approve: draft becomes recommended]
    Agent --- DB[(SQLite or TimescaleDB)]
    Agent --- SNAP[(bundled snapshot or Yahoo)]
```

- **Forecasting** fits the enabled models (`config/models.toml`) and picks one per group on data it held back.
- **Risk** reports VaR, expected shortfall and a traffic light for the draft portfolio.
- **The critic** is rule-based. Every objection points at a stored number, such as "the predicted move is smaller than this model's own error".
- **Anything that can't run is skipped, with the reason,** and the run still finishes.

Design choices are in `docs/adr/` and `docs/DESIGN_HISTORY.md`.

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

For the neural models, RL agents and breach model, use `make install-full` and set `HEAVY_MODELS=on`.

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
| `HEAVY_MODELS` | `auto` | neural models and the breach model: `auto` (off in demo mode), `on` or `off` |
| `API_KEYS` | empty | comma-separated keys for the REST API |

Model choices are in `config/models.toml` and risk settings in `config/risk.toml`. A new customer setup is a folder under `customers/` with no code change (`docs/ONBOARDING.md`).

## Reproduce the numbers

```bash
make install-full
make test        # unit and end-to-end tests with coverage
make study       # forecast and VaR studies (about 30 minutes on 2 CPUs)
make backtest    # stock selector, portfolio methods and RL (about 15 minutes)
make evals       # agent eval, RAG gold set, retrieval eval
```

## Limitations

- **Survivorship bias.** The stocks are today's large caps applied to the past. That flatters every strategy, and equal weight most, so none of the returns are achievable figures.
- **One test period,** in which prices mostly rose.
- **A modest tuning search.** None of 40 network settings beat naive, which isn't proof that none could.
- **No single-stock option history.** Implied volatility is compared at index level only, through VIX and India VIX.
- **Flat risk-free rates:** 4% for the US and 6.5% for India, not each year's actual rate. India's benchmark is a price index without dividends.
- **Company ratios aren't point-in-time,** so the fundamental screen isn't backtested.
- **Not tested live:** PostgreSQL, Qdrant server, Ollama, Groq and Gemini are covered by SQLite, embedded Qdrant and mocked HTTP. LLM answer quality isn't measured yet.
- **NSE holidays stop at 2026.** Later forecast dates are weekdays, with a warning.

## Licence

MIT. See [LICENSE](LICENSE). Market data from Yahoo Finance is for personal and research use under Yahoo's terms. It isn't covered by this licence.
