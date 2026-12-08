# Model card

## What's here

Thirteen forecasting models in three groups, plus a portfolio risk module. [MODELS.md](MODELS.md) explains each one and how it fails.

| Group | Models | Picked on |
|---|---|---|
| Returns | naive, ARIMA, CNN-LSTM, GNN-LSTM | Price error |
| Volatility | rolling std, EWMA, ARCH, GARCH, EGARCH, GJR-GARCH | QLIKE |
| Distribution | Monte Carlo: GBM, GBM with GARCH shocks, block bootstrap | CRPS |
| Portfolio risk | EWMA + EVT VaR, breach-probability model | Always reported, not selected |

For each stock the app fits every enabled model on past data and picks one per group on dates it held back. The groups are never ranked against each other.

## Intended use

Research context: how much a stock or a portfolio might move, and whether a predicted move is larger than the model's own error. Not trading signals, not position sizing, not investment advice.

## How well they work

Measured on a locked test period, November 2023 to November 2026. Details: [forecast_study.md](forecast_study.md), [var_study.md](var_study.md).

| Question | Answer |
|---|---|
| Do return models beat "no change"? | No, none of them, at any horizon |
| Do volatility models beat simple averages? | Lower error everywhere, but not significantly |
| Is the 99% portfolio VaR reliable? | Filtered historical (with or without EVT) and GARCH + EVT: yes. EWMA with a normal tail: no, breached twice as often as it should be |
| Does the breach model beat volatility alone? | Not on the accuracy of its probabilities. It ranked days better in one of five comparisons, on nine events |

## The neural networks

- **Size:** about 3,300 weights (CNN-LSTM) and 2,100 (GNN-LSTM). One network per market, trained on 12 stocks.
- **Inputs:** 40 days of returns, volatility, volume and RSI, all scaled by each stock's own recent volatility.
- **Training:** AdamW with weight decay, 20% dropout, at most 25 epochs, early stopping on the latest 25% of dates. Training labels end 5 sessions before that block. Seed 7. Settings were tuned on dates before the test period; none of the 40 tried beat naive.
- **Intervals:** from the network's own errors on the validation block.
- **Cost:** 1 to 14 seconds a fit for 12 stocks on 2 CPUs.
- **Known failure:** they learned the market's upward drift and each stock's volatility, and nothing else.

## Limits

- Large caps that still trade today (survivorship bias).
- One test period, in which prices mostly rose.
- Networks and RL agents had a modest search: 20 and 10 settings each.
- The breach model has few large losses to learn from.
- Indian forecast dates after 2026 are plain weekdays until NSE publishes its holidays (the app warns you).
