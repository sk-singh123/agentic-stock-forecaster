# Forecast study tables

Written by `python -m research.forecast_summary`; don't edit by hand. The discussion is in [forecast_study.md](../forecast_study.md).

Locked test period: 36 monthly forecast dates per market, US 2023-11-30 to 2026-11-05, India 2023-11-10 to 2026-11-04. 24 stocks, 864 forecasts per model and horizon. Failed fits: none.

## Return models

MASE (absolute log-return error over the mean absolute one-day log return; lower is better). Every horizon past one day is above 1 even for naive, so compare within a column.

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| naive | 1.023 | 2.458 | 3.560 | 5.068 |
| arima | 1.041 | 2.460 | 3.565 | 5.009 |
| cnn_lstm | 1.023 | 2.443 | 3.545 | 4.961 |
| gnn_lstm | 1.022 | 2.444 | 3.548 | 4.962 |

Difference from naive, with Holm-adjusted p-values over all 12 tests (negative is better than naive):

| Model | Against | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|---|
| arima | naive | +0.017 (p=0.10) | +0.002 (p=1.00) | +0.005 (p=1.00) | -0.060 (p=1.00) |
| cnn_lstm | naive | -0.001 (p=1.00) | -0.014 (p=1.00) | -0.015 (p=1.00) | -0.107 (p=0.44) |
| gnn_lstm | naive | -0.001 (p=1.00) | -0.014 (p=1.00) | -0.012 (p=1.00) | -0.106 (p=0.44) |

RMSE, in percent:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| naive | 1.539 | 3.609 | 5.082 | 7.245 |
| arima | 1.556 | 3.596 | 5.082 | 7.208 |
| cnn_lstm | 1.538 | 3.578 | 5.057 | 7.148 |
| gnn_lstm | 1.538 | 3.579 | 5.059 | 7.151 |

Directional accuracy, where the model forecast a move at all (naive never does, and a network that early stopping left at its starting point doesn't either):

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| arima | 47.8% | 53.0% | 53.2% | 58.1% |
| cnn_lstm | 51.3% | 54.6% | 54.2% | 59.1% |
| gnn_lstm | 51.3% | 54.6% | 54.2% | 59.1% |

What "always up" scores on the same rows. A model with the same number as here has learned nothing about direction:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| arima | 51.4% | 53.2% | 53.8% | 58.4% |
| cnn_lstm | 51.3% | 54.6% | 54.2% | 59.1% |
| gnn_lstm | 51.3% | 54.6% | 54.2% | 59.1% |

How often it forecast a fall:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| arima | 18.4% | 2.1% | 0.8% | 0.3% |
| cnn_lstm | 0.0% | 0.0% | 0.0% | 0.0% |
| gnn_lstm | 0.0% | 0.0% | 0.0% | 0.0% |

CRPS, in percent (lower is better), and its difference from naive:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| naive | 0.816 | 1.917 | 2.765 | 3.931 |
| arima | 0.838 | 1.938 | 2.781 | 3.953 |
| cnn_lstm | 0.817 | 1.891 | 2.762 | 3.932 |
| gnn_lstm | 0.817 | 1.891 | 2.762 | 3.933 |

| Model | Against | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|---|
| arima | naive | +0.022 (p=0.01) **worse** | +0.021 (p=1.00) | +0.015 (p=1.00) | +0.022 (p=1.00) |
| cnn_lstm | naive | +0.001 (p=1.00) | -0.026 (p=1.00) | -0.004 (p=1.00) | +0.001 (p=1.00) |
| gnn_lstm | naive | +0.001 (p=1.00) | -0.026 (p=1.00) | -0.003 (p=1.00) | +0.001 (p=1.00) |

Coverage of the 80% and 95% intervals:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| naive | 81.8% | 80.4% | 78.9% | 78.1% |
| arima | 88.1% | 85.5% | 85.2% | 84.6% |
| cnn_lstm | 77.0% | 81.1% | 77.2% | 78.1% |
| gnn_lstm | 77.0% | 81.1% | 77.1% | 78.1% |

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| naive | 94.0% | 91.7% | 91.7% | 92.0% |
| arima | 96.9% | 95.3% | 95.7% | 95.5% |
| cnn_lstm | 94.4% | 93.2% | 92.1% | 91.7% |
| gnn_lstm | 94.4% | 93.2% | 92.1% | 91.7% |

Rank correlation between forecast and outcome across stocks on the same date, averaged over dates (t-statistic below). Zero means the model can't tell which stocks will do better:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| arima | -0.054 | -0.015 | -0.047 | -0.007 |
| cnn_lstm | 0.042 | 0.082 | 0.058 | 0.093 |
| gnn_lstm | 0.042 | 0.082 | 0.060 | 0.090 |

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| arima | -1.57 | -0.38 | -1.13 | -0.19 |
| cnn_lstm | 0.87 | 1.86 | 1.24 | 1.90 |
| gnn_lstm | 0.85 | 1.86 | 1.31 | 1.84 |

Rank correlation between the forecast and the stock's own recent volatility. Near 1 means the model ranks stocks simply by how volatile they are:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| arima | 0.08 | 0.21 | 0.23 | 0.23 |
| cnn_lstm | 0.95 | 0.98 | 0.99 | 1.00 |
| gnn_lstm | 0.97 | 0.99 | 1.00 | 1.00 |

Average forecast, in percent:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| naive | 0.00 | 0.00 | 0.00 | 0.00 |
| arima | 0.06 | 0.28 | 0.55 | 1.10 |
| cnn_lstm | 0.04 | 0.26 | 0.55 | 1.13 |
| gnn_lstm | 0.04 | 0.25 | 0.54 | 1.12 |

Average outcome: 0.09% at h=1, 0.37% at h=5, 0.51% at h=10, 1.08% at h=20.

![Return models against naive](forecast_returns.png)

## Volatility models

QLIKE against realized variance (lower is better):

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| rolling_std | 1.811 | 1.916 | 1.926 | 1.894 |
| ewma | 1.776 | 1.912 | 1.937 | 1.916 |
| arch | 1.764 | 1.847 | 1.885 | 1.891 |
| garch | 1.743 | 1.825 | 1.855 | 1.846 |
| egarch | 1.741 | 1.813 | 1.858 | 1.839 |
| gjr_garch | 1.761 | 1.818 | 1.857 | 1.846 |

Difference in QLIKE, Holm-adjusted over all 32 tests (negative is better than the baseline):

| Model | Against | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|---|
| arch | rolling_std | -0.047 (p=1.00) | -0.070 (p=1.00) | -0.041 (p=1.00) | -0.003 (p=1.00) |
| garch | rolling_std | -0.068 (p=0.95) | -0.091 (p=0.95) | -0.071 (p=0.58) | -0.048 (p=1.00) |
| egarch | rolling_std | -0.070 (p=1.00) | -0.104 (p=0.18) | -0.069 (p=0.22) | -0.055 (p=0.33) |
| gjr_garch | rolling_std | -0.050 (p=1.00) | -0.098 (p=0.65) | -0.070 (p=0.56) | -0.047 (p=1.00) |
| arch | ewma | -0.011 (p=1.00) | -0.066 (p=1.00) | -0.052 (p=1.00) | -0.025 (p=1.00) |
| garch | ewma | -0.033 (p=1.00) | -0.087 (p=1.00) | -0.082 (p=1.00) | -0.070 (p=1.00) |
| egarch | ewma | -0.034 (p=1.00) | -0.100 (p=0.98) | -0.080 (p=0.71) | -0.077 (p=0.39) |
| gjr_garch | ewma | -0.014 (p=1.00) | -0.094 (p=1.00) | -0.081 (p=1.00) | -0.070 (p=0.95) |

MSE of daily variance, in percent to the fourth power:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| rolling_std | 32.3 | 19.3 | 17.8 | 7.8 |
| ewma | 32.1 | 16.7 | 16.7 | 7.7 |
| arch | 33.7 | 17.9 | 17.9 | 8.1 |
| garch | 31.0 | 17.1 | 17.0 | 7.4 |
| egarch | 30.8 | 15.4 | 15.8 | 6.6 |
| gjr_garch | 33.0 | 15.7 | 16.8 | 7.8 |

![Volatility models](forecast_volatility.png)

## Monte Carlo models

Share of losses beyond the 95% VaR (target 5%) and Kupiec p-values. Stocks on one date move together, so these p-values reject too easily:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| mc_gbm | 4.5% | 5.0% | 6.4% | 5.8% |
| mc_gbm_garch | 4.5% | 5.2% | 5.8% | 5.7% |
| mc_bootstrap | 5.2% | 5.7% | 6.4% | 5.9% |

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| mc_gbm | 0.505 | 0.975 | 0.077 | 0.300 |
| mc_gbm_garch | 0.505 | 0.780 | 0.300 | 0.375 |
| mc_bootstrap | 0.780 | 0.375 | 0.077 | 0.236 |

Share beyond the 99% VaR (target 1%) and Kupiec p-values:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| mc_gbm | 1.0% | 2.7% | 2.1% | 2.2% |
| mc_gbm_garch | 0.5% | 1.3% | 1.3% | 1.7% |
| mc_bootstrap | 0.7% | 1.5% | 1.4% | 2.0% |

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| mc_gbm | 0.903 | 0.000 | 0.005 | 0.002 |
| mc_gbm_garch | 0.076 | 0.439 | 0.439 | 0.049 |
| mc_bootstrap | 0.339 | 0.165 | 0.278 | 0.012 |

CVaR 95% error in percentage points (actual average loss beyond VaR, minus predicted CVaR; positive means the model understated it):

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| mc_gbm | 0.18 | 1.24 | 1.08 | 1.71 |
| mc_gbm_garch | -0.23 | 0.47 | 0.78 | 0.75 |
| mc_bootstrap | -0.21 | 0.40 | 0.60 | 1.04 |

Coverage of the 80% and 95% intervals:

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| mc_gbm | 81.8% | 82.5% | 80.1% | 80.6% |
| mc_gbm_garch | 80.0% | 80.9% | 78.5% | 78.1% |
| mc_bootstrap | 77.2% | 78.8% | 78.5% | 78.4% |

| Model | h=1 | h=5 | h=10 | h=20 |
|---|---|---|---|---|
| mc_gbm | 94.6% | 92.5% | 92.6% | 92.6% |
| mc_gbm_garch | 95.7% | 93.6% | 93.8% | 94.4% |
| mc_bootstrap | 94.8% | 93.2% | 92.8% | 92.7% |

![VaR breach rates](forecast_var.png)

## Runtime

Seconds per stock per forecast date. The neural models train one network for 12 stocks; their time is shared between them.

| Model | Mean | Max |
|---|---|---|
| naive | 0.000 | 0.001 |
| arima | 0.056 | 0.198 |
| cnn_lstm | 0.298 | 1.159 |
| gnn_lstm | 0.215 | 0.827 |
| rolling_std | 0.000 | 0.006 |
| ewma | 0.000 | 0.002 |
| arch | 0.101 | 0.579 |
| garch | 0.020 | 0.062 |
| egarch | 0.024 | 0.068 |
| gjr_garch | 0.027 | 0.062 |
| mc_gbm | 0.000 | 0.005 |
| mc_gbm_garch | 0.021 | 0.064 |
| mc_bootstrap | 0.000 | 0.005 |
