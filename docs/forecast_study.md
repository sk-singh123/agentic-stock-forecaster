# Forecast study: what can these models predict?

## Short answer

- **Direction: nothing.** No return model beats "the price stays where it is" after correcting for multiple tests. The two neural networks learned "prices drift up, volatile stocks more", and nothing else.
- **Volatility: probably something.** GARCH-type models had lower error (QLIKE) than both simple baselines at every horizon. With 36 months of evidence, none of those gaps is statistically significant.
- **Range: usable at 95%, not at 99%.** Monte Carlo 95% VaR was breached about as often as it should be. With normal shocks, the 99% VaR was breached about twice as often beyond one day.

All tables: [results/forecast_tables.md](results/forecast_tables.md).

## How I tested

- **Data:** adjusted daily closes and volume from `data/snapshots/2026-12-04`, from January 2018.
- **Stocks:** 24, picked by walking the curated sector lists in order: 12 US and 12 NSE. A fixed rule keeps me from choosing ones that flatter a model.
- **Forecast dates:** 48 a month apart per market. The first 12 were for development. The last 36 (November 2023 to November 2026) are a locked test period, and every number here comes from them. The networks' settings were tuned on the first 12 (see below).
- **What a model sees:** everything up to the close of the forecast date, and nothing after. History grows over time (an expanding window), from at least 750 sessions.
- **No overlap:** forecasts run 20 sessions and dates are 21 apart, so no two scored windows share a day. Inside the neural models, the last training label ends at least 5 sessions before the validation block starts.
- **Scoring:** 864 forecasts per model at 1, 5, 10 and 20 sessions. No fit failed.
- **Significance:** Diebold-Mariano tests on the 36 monthly averages, not on 864 forecasts, because stocks on one date move together. P-values are Holm-corrected within each table.

Run on 9 December 2026 (Linux, 2 CPUs, Python 3.12.3, torch 2.13.0): 17 minutes.

```bash
make forecast-study
```

## Returns

MASE, lower is better. Horizons past a day are above 1 even for naive, so compare within a column.

| Model | 1 session | 5 | 10 | 20 |
|---|---|---|---|---|
| naive | 1.023 | 2.458 | 3.560 | 5.068 |
| arima | 1.041 | 2.460 | 3.565 | 5.009 |
| cnn_lstm | 1.023 | 2.443 | 3.545 | 4.961 |
| gnn_lstm | 1.022 | 2.444 | 3.548 | 4.962 |

| Model | Beats naive? (Holm p, at 1 / 5 / 10 / 20 sessions) |
|---|---|
| arima | No (0.10 and worse / 1.00 / 1.00 / 1.00). Its full distribution is significantly worse at one session (CRPS, p = 0.01) |
| cnn_lstm | No (1.00 / 1.00 / 1.00 / 0.44) |
| gnn_lstm | No (1.00 / 1.00 / 1.00 / 0.44) |

### What the networks learned

They're 0.1% to 2.1% better than naive, which looks like a small edge until you look inside:

- **They never forecast a fall.** Where they forecast a move at all, they were right 59.1% of the time at 20 sessions. "Always up" scores 59.1% on the same days.
- **They rank stocks by volatility.** The rank correlation between their forecast and the stock's own recent volatility is 0.95 to 1.00. They're saying "up, in proportion to how much it moves".
- **The graph made no difference.** GNN-LSTM and CNN-LSTM are nearly identical at every horizon.
- **Training barely helped.** In one fit in six, early stopping kept the starting point, which is the naive forecast. The median fit stopped improving after three passes.

So the gain over naive is the market's upward drift over a period when prices rose. A one-line drift model would give much the same thing. In the 12 development months, when there was less drift to catch, both networks were slightly worse than naive at 10 and 20 sessions.

### Did tuning help?

No. `make tune` tried 20 settings of each network (window, size, dropout, learning rate, weight decay, validation share, patience) on the 12 development dates in both markets. The score is error divided by naive's, averaged over horizons, so below 1 beats naive.

| Network | Best of 20 | Worst of 20 | Before tuning | Settings that beat naive |
|---|---|---|---|---|
| cnn_lstm | 1.0002 | 1.0051 | 1.0019 | 0 |
| gnn_lstm | 1.0000 | 1.0053 | 1.0025 | 0 |

**Not one of the 40 beat naive, even on the data used to choose it.** The winner for both was smaller and slower to learn (12 hidden units, learning rate 0.001, a quarter of the dates held out), so the search preferred networks that stray less from naive.

On the locked test, tuning made the networks worse at 1, 5 and 10 sessions and better at 20:

| Model | 1 session | 5 | 10 | 20 |
|---|---|---|---|---|
| cnn_lstm before tuning | 1.021 | 2.432 | 3.538 | 4.975 |
| cnn_lstm tuned | 1.023 | 2.443 | 3.545 | 4.961 |
| gnn_lstm before tuning | 1.019 | 2.437 | 3.541 | 4.978 |
| gnn_lstm tuned | 1.022 | 2.444 | 3.548 | 4.962 |

This was a second look at the locked period, so the tuned p-values are slightly too kind. It doesn't matter here: nothing is close to significant either way.

## Volatility

QLIKE, lower is better:

| Model | 1 session | 5 | 10 | 20 |
|---|---|---|---|---|
| rolling_std (baseline) | 1.811 | 1.916 | 1.926 | 1.894 |
| ewma (baseline) | 1.776 | 1.912 | 1.937 | 1.916 |
| arch | 1.764 | 1.847 | 1.885 | 1.891 |
| garch | 1.743 | 1.825 | 1.855 | 1.846 |
| egarch | 1.741 | 1.813 | 1.858 | 1.839 |
| gjr_garch | 1.761 | 1.818 | 1.857 | 1.846 |

All four beat both baselines in every column. (On MSE, which one extreme day can dominate, the picture is mixed.) The strongest case is EGARCH against rolling standard deviation at 5 sessions (Holm p = 0.18). A consistent direction across 32 comparisons is encouraging, but the comparisons share the same dates and stocks, so it isn't 32 pieces of evidence.

Realized variance here is the sum of squared daily returns, which is a noisy measure, above all at one session. Intraday data would give a sharper test.

## Distribution

| Model | 95% VaR breached (target 5%) at 1 / 5 / 10 / 20 | 99% VaR breached (target 1%) |
|---|---|---|
| mc_gbm | 4.5% / 5.0% / 6.4% / 5.8% | 1.0% / 2.7% / 2.1% / 2.2% |
| mc_gbm_garch | 4.5% / 5.2% / 5.8% / 5.7% | 0.5% / 1.3% / 1.3% / 1.7% |
| mc_bootstrap | 5.2% / 5.7% / 6.4% / 5.9% | 0.7% / 1.5% / 1.4% / 2.0% |

Normal shocks (`mc_gbm`) fail the Kupiec test at 99% at every horizon past one day. GARCH shocks or resampled returns mostly pass. All three understate the average loss in the worst cases at longer horizons, by 0.4 to 1.7 percentage points past one session. Kupiec's test assumes independent observations, and stocks on one date aren't, so it rejects too easily here.

## Limits

- **Survivorship:** 24 large caps that still trade today.
- **One period,** in which prices mostly rose. The drift result would look different in a bear market.
- **A modest search.** Twenty settings per network, one seed, one year of development dates. This says these networks found nothing, not that no network could.
- **Daily data only.** Any pattern inside the day is invisible here.
