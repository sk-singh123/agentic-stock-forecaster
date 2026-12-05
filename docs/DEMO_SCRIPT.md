# Five-minute demo

What I show, in this order, on the live Space (light mode, no LLM) or locally with the API running.

**0:00, the problem (30 s).** A small advisory desk rebuilds the same watchlist spreadsheet every week: prices, ratios, risk, news, then a note for the committee. I built an agent that does the mechanical part, leaves the decision with a person, and says what it couldn't do.

**0:30, select and analyse (1 min).** In Stock Selection, pick India, all sectors, N = 6, cap 30%, source "Bundled snapshot". Click Select and Analyze. Point at the sidebar: the data date, the "not investment advice" line, and "LLM: off (LLM steps are skipped)".

**1:30, forecasts and the critic (1 min).** Go to Forecasting and run the default models. Show the held-out table and the MASE column. Then give the one-line headline from `docs/forecast_study.md`. Go to Critics. Each objection points at a number, for example "predicted move smaller than this model's own backtested error".

**2:30, what happens when things break (1 min).** Go to News, tick sentiment and refresh. The sentiment step is marked skipped with the reason. Go to Ask: same thing. Then show `evals/results/agent_eval.md`: 20 scripted failures, with the branch the agent took for each and the message the user saw.

**3:30, the API and the approval gate (1 min).**

```bash
curl -X POST localhost:8000/v1/runs -H "content-type: application/json" \
  -d '{"universe":["TCS.NS","INFY.NS","HDFCBANK.NS","ITC.NS"],"start_date":"2023-01-01","end_date":"2026-12-04","max_weight":0.35}'
curl localhost:8000/v1/runs/<id>                 # portfolio.status = draft_awaiting_approval
curl localhost:8000/v1/runs/<id>/trace           # every node, latency, LLM calls
curl -X POST localhost:8000/v1/runs/<id>/ask -H "content-type: application/json" -d '{"question":"how risky is ITC?"}'
curl -X POST localhost:8000/v1/runs/<id>/approve -H "content-type: application/json" -d '{"reviewer":"me"}'
```

**4:30, the honest bit (30 s).** Open the quant report's results table and read the Sharpe ratio together with its bootstrap confidence interval, not on its own. The point of the project is a reliable research workflow, not a claim that it beats the market.
