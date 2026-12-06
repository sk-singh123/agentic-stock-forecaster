# Forecast study: do any of the models beat "tomorrow = today"?

## Question

The forecasting stage fits seven models. Before I let any of them influence a decision, I wanted to know whether any of them forecasts daily closing prices better than the naive forecast (the last close carried forward), on stocks and dates they weren't tuned on.

## Data and protocol

- **Data:** adjusted daily closes from the bundled snapshot (`data/snapshots/2026-12-04`, SHA-256 in its manifest).
- **Stocks:** 24, picked by walking the curated sector lists round-robin: 12 US and 12 NSE, across 12 sectors. Picking stocks by a fixed rule, not by results, keeps me from choosing ones that flatter a model.
- **Origins:** 24 monthly forecast origins per stock, 21 trading sessions apart, ending 20 sessions before the snapshot's last day. US and Indian calendars differ, so there are 48 distinct origin dates in total.
- **Training window:** at every origin, every model sees the same last 750 sessions (about 3 years) and nothing after the origin.
- **Horizons:** 1, 5, 10 and 20 sessions ahead, all from one 20-step forecast path.
- **Models:** naive, drift, Theta, ARIMA (ADF-chosen differencing, AIC-chosen order), damped ETS and lag-ridge, all as used in the dashboard. Plus NHITS, as one global model per origin per market, trained on the log prices of that market's 12 stocks (input 120, at most 300 steps, robust scaling, seed 7, CPU).
- **Scoring:**
  - MASE is the absolute error divided by the in-sample mean absolute one-day change. Multi-day horizons sit far above 1 for every model, so compare models within a column.
  - MAPE is shown too.
  - Every model is scored on the same 576 (stock, origin) pairs per horizon. No fit failed.

Commands, run on 6 Dec 2026 in the cloud workspace (Linux, 2 vCPU, Python 3.12.13, torch 2.13.0 CPU, neuralforecast 3.2.0):

```bash
python -m research.forecast_study --nhits --origins 24 --per-country 12
python -m research.forecast_summary --mlflow
```

The statistical models took 186 s. NHITS took 48 fits, at 24.6 s each on average.

## Results

MASE by model and horizon (lower is better):

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| naive | 1.253 | 3.145 | 4.448 | 6.364 |
| drift | 1.251 | 3.153 | 4.493 | 6.361 |
| theta | 1.258 | 3.150 | 4.460 | 6.327 |
| arima | 1.266 | 3.160 | 4.451 | 6.377 |
| ets | 1.262 | 3.160 | 4.515 | 6.481 |
| lag_ridge | 1.267 | 3.194 | 4.540 | 6.440 |
| nhits | 1.379 | 4.144 | 5.951 | 8.223 |

MAPE:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| naive | 1.11% | 2.82% | 3.98% | 5.75% |
| drift | 1.11% | 2.83% | 4.03% | 5.78% |
| theta | 1.11% | 2.82% | 4.00% | 5.74% |
| arima | 1.12% | 2.84% | 3.99% | 5.77% |
| ets | 1.11% | 2.83% | 4.04% | 5.84% |
| lag_ridge | 1.12% | 2.87% | 4.07% | 5.86% |
| nhits | 1.22% | 3.75% | 5.40% | 7.51% |

At 10 sessions, with 95% confidence intervals from resampling whole origin dates:

| Model | MASE | 95% CI |
|---|---|---|
| naive | 4.448 | 4.00 to 4.93 |
| arima | 4.451 | 4.00 to 4.94 |
| theta | 4.460 | 4.01 to 4.93 |
| drift | 4.493 | 4.05 to 4.95 |
| ets | 4.515 | 4.08 to 4.97 |
| lag_ridge | 4.540 | 4.11 to 5.00 |
| nhits | 5.951 | 5.52 to 6.44 |

I resample dates, not individual forecasts, because stocks forecast from the same date share that week's market move. Treating the 576 errors as independent would make the intervals look much narrower than they are.

### Is any difference real?

For each model and horizon, I averaged the loss differential against naive across stocks at each origin date. Then I ran a Diebold-Mariano test (Harvey-Leybourne-Newbold correction) on that series of 48 dates and corrected the 24 p-values with Holm. Below: the mean MASE difference against naive (positive means worse than naive), with the Holm-adjusted p-value.

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| drift | -0.002 (p=1.00) | +0.008 (p=1.00) | +0.045 (p=1.00) | -0.003 (p=1.00) |
| theta | +0.005 (p=1.00) | +0.005 (p=1.00) | +0.012 (p=1.00) | -0.036 (p=1.00) |
| arima | +0.013 (p=1.00) | +0.015 (p=1.00) | +0.003 (p=1.00) | +0.013 (p=1.00) |
| ets | +0.009 (p=1.00) | +0.015 (p=1.00) | +0.067 (p=1.00) | +0.117 (p=0.69) |
| lag_ridge | +0.014 (p=1.00) | +0.049 (p=1.00) | +0.092 (p=1.00) | +0.076 (p=1.00) |
| nhits | +0.126 (p<0.01) | +0.999 (p<0.01) | +1.503 (p<0.01) | +1.859 (p<0.01) |

I also ran the project's existing per-stock test (`forecasting.model_comparison.diebold_mariano_test`, at h=5) on each stock's 24 origins, with Holm across the 24 stocks. No model was significantly better or worse than naive on any single stock. With 24 points per stock that test has little power, so the panel test above is the one to read.

## What I found

1. **No statistical model beats naive.** Drift, Theta and ARIMA are within 1% of naive at every horizon, and nothing survives the Holm correction. ETS is the only one with an unadjusted p below 0.05 (h=20, p=0.03), and that is in the wrong direction: ETS is slightly worse. Daily large-cap prices behave close to a random walk, and these models agree.
2. **NHITS, in this small CPU configuration, is clearly worse.** It is 34% worse than naive at h=10 (MASE 5.95 against 4.45), and significantly so at every horizon. I checked it wasn't a bug, such as forecasts aligned to the wrong day. If that were the problem, the 1-day MASE would be about √2 × 1.25 ≈ 1.77, and it's 1.38. The actual problem is bias: over 20 sessions NHITS forecast a mean move of +1.78%, while prices actually moved +0.93% and naive is close to unbiased. It extrapolates recent trends. I didn't tune it (no search over input size, steps or loss), so this says *this NHITS setup loses*, not that NHITS can't work.
3. **The old README line "MAPE around 2% at a 14-day horizon" was wrong.** Measured MAPE is 3.98% at 10 sessions and 5.75% at 20 for naive, so about 4.5–5% at 14 sessions. That line is gone from the README.

## Error analysis (h=10)

By trailing 60-day volatility at the origin (terciles: below 20.1%, 20.1–26.2%, above 26.2%):

| Model | calm | normal | volatile |
|---|---|---|---|
| naive | 4.38 | 4.08 | 4.89 |
| drift | 4.44 | 4.11 | 4.93 |
| theta | 4.38 | 4.09 | 4.91 |
| arima | 4.36 | 4.10 | 4.89 |
| ets | 4.39 | 4.16 | 4.99 |
| lag_ridge | 4.48 | 4.19 | 4.96 |
| nhits | 5.29 | 5.56 | 7.01 |

Every model does worst after volatile stretches, and NHITS degrades the most (7.01 against naive's 4.89). The surprise is that "calm" isn't the easiest regime. My guess, which I haven't tested: MASE divides by the in-sample one-day change, and that is small after a calm stretch, so an ordinary move afterwards scores as a large scaled error.

By sector, naive against the best statistical model and NHITS:

| Sector | naive | best statistical | nhits |
|---|---|---|---|
| Automobiles | 5.48 | lag_ridge 5.39 | 7.37 |
| Banking | 4.71 | arima 4.69 | 6.45 |
| Communication Services | 5.51 | theta 5.56 | 6.23 |
| Consumer Discretionary | 3.73 | arima 3.69 | 5.61 |
| Consumer Staples | 3.70 | arima 3.67 | 4.55 |
| Energy | 3.79 | arima 3.80 | 5.52 |
| Financials | 5.23 | theta 5.24 | 6.78 |
| Healthcare | 5.32 | arima 5.30 | 6.97 |
| IT Services | 3.87 | ets 3.84 | 4.16 |
| Industrials | 5.72 | lag_ridge 5.68 | 9.95 |
| Pharmaceuticals | 4.18 | arima 4.17 | 4.89 |
| Technology | 4.03 | theta 3.99 | 6.52 |

The "best statistical model" per sector changes from row to row and wins by at most 0.09. That looks like noise, not a sector where one method has an edge. Only two stocks per sector are in the sample, so I wouldn't read more into it.

## Limits

- 24 large caps that still trade today, so this sample has survivorship bias (see the quant report).
- Point forecasts only. I didn't score the prediction bands here.
- NHITS ran untuned on CPU. A proper comparison would tune it on a validation period that is separate from these origins.
- One snapshot and one period (2024–2026 origins). The result may not hold in a different market regime.

## What changed in the app because of this

The dashboard and the critic already compare each model's predicted move with its own backtested error. This study is why the critic's "predicted move is smaller than this model's typical error" objection fires for almost every stock in the weekly report. That is the correct reading of these numbers, not a bug.

Runs are tracked in MLflow (`mlruns.db`, local SQLite store, experiment `rolling-origin-forecast-study`, one run per model). Raw errors are in `research/results/forecast_errors.parquet`.
