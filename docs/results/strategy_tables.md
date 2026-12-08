# Portfolio and RL tables

Written by `python -m research.strategy_study`; don't edit by hand. The discussion is in [quant_report.md](../quant_report.md).

Locked test period, after 15 bps per unit traded. These are today's large caps applied to the past (survivorship bias), which flatters every strategy and equal weight most. About three years is too short to tell strategies with similar Sharpe ratios apart.

## US, 2023-12-04 to 2026-12-04

Risk-free rate 4.0%. The deflated Sharpe ratio allows for 31 trials.

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Turnover a year | Deflated Sharpe | Sharpe minus equal weight [95% CI] |
|---|---|---|---|---|---|---|---|---|
| max_sharpe_gnn_lstm | 22.1% | 12.6% | 1.33 | 1.97 | -11.8% | 1.9x | 0.69 | +0.05 [-0.63, +0.71] |
| max_sharpe_cnn_lstm | 21.9% | 12.5% | 1.33 | 1.98 | -12.2% | 1.9x | 0.69 | +0.05 [-0.64, +0.70] |
| equal_weight | 21.4% | 12.7% | 1.28 | 1.89 | -14.8% | 0.3x | 0.66 | – |
| risk_parity | 19.3% | 11.3% | 1.27 | 1.87 | -12.2% | 0.4x | 0.65 | -0.01 [-0.30, +0.34] |
| ppo (median of 5 seeds; range 1.14 to 1.26) | 19.7% | 11.9% | 1.23 | 1.82 | -13.8% | 1.8x | 0.63 | -0.05 [-0.13, +0.02] |
| buy_and_hold | 19.4% | 13.5% | 1.09 | 1.59 | -16.4% | 0.0x | 0.53 | -0.19 [-0.49, +0.03] |
| min_variance | 15.9% | 10.5% | 1.07 | 1.56 | -9.3% | 0.7x | 0.52 | -0.20 [-0.93, +0.53] |
| market_index | 18.1% | 15.9% | 0.87 | 1.27 | -18.8% | 0.0x | – | – |
| max_sharpe_momentum | 14.5% | 15.0% | 0.71 | 1.03 | -20.9% | 3.1x | 0.29 | -0.56 [-1.33, +0.11] |
| min_cvar | 11.1% | 11.9% | 0.61 | 0.86 | -18.6% | 3.7x | 0.23 | -0.67 [-1.53, +0.15] |
| dqn (median of 5 seeds; range -0.23 to 0.75) | 9.6% | 14.1% | 0.43 | 0.61 | -19.3% | 20.9x | 0.15 | -0.84 [-1.85, -0.03] |
| max_sharpe_arima | 7.4% | 12.6% | 0.31 | 0.44 | -16.9% | 1.8x | 0.10 | -0.97 [-1.65, -0.40] |

![US growth of 1](strategies_us.png)

## India, 2023-11-15 to 2026-12-04

Risk-free rate 6.5%. The deflated Sharpe ratio allows for 31 trials.

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Turnover a year | Deflated Sharpe | Sharpe minus equal weight [95% CI] |
|---|---|---|---|---|---|---|---|---|
| market_index | 9.8% | 13.6% | 0.28 | 0.39 | -15.8% | 0.0x | – | – |
| equal_weight | 9.5% | 12.6% | 0.27 | 0.39 | -22.0% | 0.2x | 0.30 | – |
| buy_and_hold | 9.2% | 12.9% | 0.24 | 0.35 | -21.8% | 0.0x | 0.29 | -0.02 [-0.13, +0.08] |
| risk_parity | 8.1% | 12.0% | 0.17 | 0.25 | -23.5% | 0.3x | 0.25 | -0.10 [-0.21, +0.02] |
| min_cvar | 8.1% | 12.6% | 0.17 | 0.24 | -25.9% | 4.1x | 0.25 | -0.10 [-0.65, +0.50] |
| max_sharpe_gnn_lstm | 7.0% | 13.3% | 0.09 | 0.12 | -28.0% | 3.1x | 0.20 | -0.18 [-0.64, +0.30] |
| max_sharpe_arima | 6.7% | 13.6% | 0.07 | 0.10 | -24.7% | 1.4x | 0.20 | -0.20 [-0.57, +0.22] |
| max_sharpe_cnn_lstm | 6.6% | 13.4% | 0.06 | 0.09 | -28.7% | 3.1x | 0.19 | -0.20 [-0.68, +0.29] |
| ppo (median of 5 seeds; range 0.01 to 0.28) | 6.7% | 12.0% | 0.06 | 0.08 | -21.9% | 6.5x | 0.19 | -0.21 [-0.47, +0.08] |
| max_sharpe_momentum | 5.4% | 15.3% | -0.01 | -0.01 | -27.6% | 2.4x | 0.16 | -0.27 [-0.82, +0.26] |
| min_variance | 4.5% | 11.5% | -0.13 | -0.18 | -28.0% | 0.8x | 0.12 | -0.39 [-0.74, -0.02] |
| dqn (median of 5 seeds; range -0.80 to -0.11) | 4.2% | 6.2% | -0.35 | -0.49 | -4.5% | 11.0x | 0.06 | -0.62 [-2.03, +0.73] |

![India growth of 1](strategies_india.png)

