# Model card: price forecasting suite

## What it is

For each stock, the forecasting stage fits several models on daily adjusted closes and picks one on held-out data:

- naive, drift, Theta, damped ETS, ARIMA (ADF-chosen differencing, AIC-chosen order) and lag-ridge in the dashboard,
- an inverse-error ensemble and an optional NHITS in the agent's default suite.

It outputs a point path up to 63 sessions ahead, with an empirical band from held-out errors.

## Intended use

Research context inside the app: a rough range for where a price might be, and a check on whether a predicted move is bigger than the model's own typical error (the critic uses this). It is not for trading signals or position sizing, and it is not investment advice.

## Evaluation

The rolling-origin study in `docs/forecast_study.md` used 24 stocks, 24 monthly origins, identical 750-session training windows and horizons of 1 to 20 sessions, on snapshot 2026-12-04, run on 6 Dec 2026.

| Horizon | Naive MASE | Best other model | NHITS MASE |
|---|---|---|---|
| 1 | 1.253 | drift 1.251 | 1.379 |
| 10 | 4.448 | arima 4.451 | 5.951 |
| 20 | 6.364 | theta 6.327 | 8.223 |

No model beats naive with statistical significance (panel Diebold-Mariano, Holm over 24 tests). NHITS is significantly worse at every horizon (Holm p < 0.01). MAPE for naive is 3.98% at 10 sessions and 5.75% at 20.

## NHITS details

- **Configuration:** a global model per market per origin, on log prices, input 120, at most 300 steps with early stopping, robust scaling, seed 7, CPU. Library versions: neuralforecast 3.2.0, torch 2.13.0.
- **Training cost on 2 vCPU:** 24.6 s per global fit on average (48 fits). The per-stock wrapper in `forecasting/models/neural_model.py` fits a 750-session series in 7.6 to 9.0 s at 100 steps.
- **Known failure:** an upward bias. Over 20 sessions it forecasts +1.78% on average against +0.93% realised. It degrades most after volatile periods (MASE 7.01 against naive's 4.89).
- **Artifacts:** each study run saves the trained models to `artifacts/models/nhits-global-<snapshot>-<market>/` (not committed). The run is logged in MLflow (`mlruns.db`, experiment `rolling-origin-forecast-study`) with its config and per-horizon metrics, so an artifact traces to the snapshot and settings that produced it.

## Serving

The chat and API `forecast` tool fits naive, drift and Theta with a held-out check on request. Over 20 calls on MSFT (real prices), latency was p50 539 ms and p95 728 ms on 2 vCPU. A saved per-stock NHITS predicts in 8 ms p50 and 11 ms p95, but I don't serve it, because it loses to naive.

## Limits

- Large caps that still trade today: survivorship bias.
- One period of origins (2024–2026).
- NHITS untuned.
- Bands are empirical held-out ranges, not calibrated probabilities.
- Indian forecast dates after 2026 are plain weekdays until the NSE holiday list is published (the app shows a warning).
