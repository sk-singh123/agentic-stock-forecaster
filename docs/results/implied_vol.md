# Implied against model volatility: tables

Written by `python -m research.implied_vol_study`; don't edit by hand. The discussion is in [implied_vol_study.md](../implied_vol_study.md).

## US: VIX and ^GSPC, 82 windows, 2020-01-29 to 2026-11-04

Realized volatility averaged 17.0%. VIX was above it in 85% of windows, by 3.9 points on average.

| Forecast | QLIKE | RMSE (points) | Correlation with realized (logs) | Average forecast | Raw implied against it | Holm p | Premium-removed implied against it | Holm p |
|---|---|---|---|---|---|---|---|---|
| GJR-GARCH | -2.537 | 8.2 | 0.68 | 17.8% | +0.040 | 1.00 | +0.052 | 1.00 |
| GARCH | -2.534 | 9.3 | 0.69 | 19.4% | +0.036 | 1.00 | +0.048 | 1.00 |
| Implied, raw | -2.497 | 9.3 | 0.71 | 20.9% | – | – | – | – |
| Implied, premium removed | -2.486 | 10.2 | 0.66 | 20.6% | – | – | – | – |
| EGARCH | -2.453 | 9.1 | 0.61 | 16.8% | -0.045 | 1.00 | -0.033 | 1.00 |
| EWMA | -2.362 | 11.2 | 0.57 | 17.0% | -0.136 | 1.00 | -0.124 | 1.00 |
| Rolling std | -2.038 | 12.7 | 0.43 | 17.5% | -0.459 | 1.00 | -0.447 | 1.00 |

Lower QLIKE is better, so a negative difference favors implied volatility.

Regression of log realized volatility, with Newey-West errors:

| Regressors | R² | Implied | GARCH |
|---|---|---|---|
| Implied only | 0.50 | 1.07 (p < 0.001) | – |
| GARCH only | 0.47 | – | 0.97 (p < 0.001) |
| Both | 0.53 | 0.68 (p < 0.001) | 0.44 (p = 0.006) |

## India: India VIX and ^NSEI, 80 windows, 2020-02-14 to 2026-11-03

Realized volatility averaged 15.1%. India VIX was above it in 76% of windows, by 2.3 points on average.

| Forecast | QLIKE | RMSE (points) | Correlation with realized (logs) | Average forecast | Raw implied against it | Holm p | Premium-removed implied against it | Holm p |
|---|---|---|---|---|---|---|---|---|
| Implied, raw | -2.669 | 7.1 | 0.67 | 17.4% | – | – | – | – |
| GJR-GARCH | -2.643 | 6.7 | 0.61 | 15.6% | -0.026 | 1.00 | +0.049 | 1.00 |
| GARCH | -2.640 | 7.0 | 0.60 | 15.9% | -0.029 | 1.00 | +0.046 | 1.00 |
| EGARCH | -2.623 | 7.9 | 0.59 | 15.0% | -0.046 | 1.00 | +0.029 | 1.00 |
| EWMA | -2.603 | 8.2 | 0.60 | 15.3% | -0.066 | 1.00 | +0.009 | 1.00 |
| Implied, premium removed | -2.594 | 7.7 | 0.64 | 16.8% | – | – | – | – |
| Rolling std | -2.465 | 10.0 | 0.47 | 15.5% | -0.204 | 0.33 | -0.129 | 1.00 |

Lower QLIKE is better, so a negative difference favors implied volatility.

Regression of log realized volatility, with Newey-West errors:

| Regressors | R² | Implied | GARCH |
|---|---|---|---|
| Implied only | 0.46 | 0.92 (p < 0.001) | – |
| GARCH only | 0.36 | – | 1.07 (p < 0.001) |
| Both | 0.46 | 0.90 (p = 0.003) | 0.03 (p = 0.946) |

![Implied, GARCH and realized volatility](implied_vol.png)
