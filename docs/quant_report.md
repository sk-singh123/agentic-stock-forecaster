# Portfolios: does any strategy beat holding everything equally?

## Short answer

No. I tested the app's own stock selector from 2019 to 2026, then eleven strategies on a locked test period from late 2023. Nothing beat equal weight by more than chance, in either market, after costs.

| Test | US Sharpe: strategy against equal weight | India |
|---|---|---|
| The app's selector, 2019–2026 | 0.49 against 0.78 | 0.39 against 0.65 |
| Best alternative to equal weight, locked test | 1.33 (max-Sharpe on GNN-LSTM forecasts) against 1.28 | none was higher; equal weight 0.27 |
| PPO, locked test (median of 5 seeds) | 1.23 against 1.28 | 0.06 against 0.27 |
| DQN, locked test (median of 5 seeds) | 0.43 against 1.28 | -0.35 against 0.27 |

Sharpe ratios are over a risk-free rate of 4% (US) and 6.5% (India).

# Part 1: the app's stock selector, 2019–2026

## Question

The dashboard's Stock Selection screens a curated large-cap universe on return, risk and liquidity, picks N stocks and allocates with a 30% cap. I wanted to know whether a portfolio built that way, rebuilt every month, would have done better than simply holding the market or holding every stock in the universe equally, after trading costs and without seeing the future.

## Data

- **Snapshot:** `data/snapshots/2026-12-04`. Yahoo adjusted daily closes from 2018-01-01 to 2026-12-04, made with `scripts/snapshot_market_data.py` on 6 Dec 2026 (yfinance 1.5.1). File hashes are in its manifest, so every number below reproduces from that folder.
- **Universe:** the curated lists in `config/market_universe.py`, with 47 US stocks and 25 NSE stocks. Every one has full history over the test period.
- **Benchmarks:**
  - US: SPY. Its adjusted close includes dividends.
  - India: the NIFTY 50 price index (^NSEI). Yahoo has no total-return version, so this benchmark misses dividends, while the portfolios include them. The India comparison is tilted against the index by about its dividend yield.
- **Equal weight:** every stock in the universe, rebalanced on the same dates at the same cost.

## Method

- **Rebalancing:** on the first trading session of each month, from July 2019 to December 2026 (90 rebalances per market).
- **No look-ahead:** at each rebalance, the selector (`screening.selection.select`, the dashboard's own function) receives prices strictly before that session. A unit test (`tests/unit/test_research.py`) checks that multiplying a stock's later prices by 3 doesn't change any earlier decision.
- **Execution lag:** weights are traded at the close of the next session and earn returns from the session after that.
- **Drift:** between rebalances, holdings move with prices.
- **Costs:** turnover is measured against the drifted weights, not last month's targets. Every unit traded pays 10 bps commission plus 5 bps slippage. (The older `portfolio/backtest.py` holds weights fixed within a period and measures turnover against the previous target. Both make costs look smaller, which is why I wrote a new one for this report.)
- **Uncertainty:** 95% confidence intervals for every metric come from a moving-block bootstrap of daily returns (20-day blocks, 2,000 draws), which keeps volatility clustering intact. Strategy-against-benchmark comparisons use a paired block bootstrap of the Sharpe difference. The monthly hit rate uses a Wilson interval.
- **One configuration fixed before I looked:** N=5, Balanced, cap 30%, the dashboard's defaults. I also ran five other variants (N ∈ {5, 8} × Conservative / Balanced / Growth). All six are reported, and the best one is judged with a Deflated Sharpe ratio for six trials.
- **Risk-free rate:** Sharpe and Sortino are over 4% a year in the US and 6.5% in India, held flat. That's roughly today's short-term rate, and higher than the average over the period, so these Sharpe ratios are on the low side.

Run on 8 December 2026 (Linux, 2 CPUs, Python 3.12.3):

```bash
python -m research.portfolio_backtest
```

## Results

### US, 2019-07-02 to 2026-12-04

| Metric | Selector (N=5, Balanced, cap 30%) | SPY | Equal weight (47 stocks) |
|---|---|---|---|
| CAGR | 11.6% [-0.5%, 23.7%] | 14.5% [-0.5%, 29.8%] | 18.6% [3.3%, 33.7%] |
| Volatility | 17.2% [13.7%, 21.9%] | 19.7% [15.9%, 24.2%] | 19.0% [14.8%, 23.9%] |
| Sharpe | 0.49 [-0.14, 1.20] | 0.58 [-0.09, 1.32] | 0.78 [0.09, 1.57] |
| Sortino | 0.69 [-0.19, 1.71] | 0.82 [-0.12, 1.99] | 1.10 [0.11, 2.35] |
| Max drawdown | -30.0% [-48.5%, -13.8%] | -33.7% [-54.1%, -15.5%] | -35.2% [-51.5%, -13.7%] |
| Calmar | 0.39 [-0.01, 1.48] | 0.43 [-0.01, 1.69] | 0.53 [0.08, 2.14] |
| Daily VaR 95% | 1.5% [1.3%, 1.9%] | 1.8% [1.5%, 2.1%] | 1.6% [1.4%, 1.9%] |
| Daily CVaR 95% | 2.5% [1.9%, 3.4%] | 3.0% [2.3%, 3.9%] | 2.8% [2.1%, 3.8%] |
| Avg monthly one-way turnover | 38.7% | n/a | 2.9% |
| Months beating SPY | 43 of 90 (48%, CI 38% to 58%) | | |

Sharpe of the selector minus SPY: -0.09 (95% CI -0.67 to +0.45; the selector is better in 37% of bootstrap draws). Selector minus equal weight: -0.29 (-0.90 to +0.20; 13%).

### India, 2019-07-02 to 2026-12-04

| Metric | Selector (N=5, Balanced, cap 30%) | NIFTY 50 (^NSEI) | Equal weight (25 stocks) |
|---|---|---|---|
| CAGR | 12.3% [-1.2%, 27.4%] | 11.2% [-3.7%, 27.5%] | 16.7% [2.6%, 31.9%] |
| Volatility | 16.8% [14.1%, 20.3%] | 17.6% [14.1%, 21.8%] | 15.8% [12.8%, 19.5%] |
| Sharpe | 0.39 [-0.37, 1.17] | 0.32 [-0.41, 1.20] | 0.65 [-0.15, 1.52] |
| Sortino | 0.56 [-0.49, 1.83] | 0.44 [-0.53, 1.76] | 0.90 [-0.20, 2.28] |
| Max drawdown | -27.8% [-50.9%, -15.3%] | -38.4% [-59.5%, -14.5%] | -32.8% [-49.4%, -12.4%] |
| Calmar | 0.44 [-0.02, 1.52] | 0.29 [-0.06, 1.64] | 0.51 [0.06, 2.24] |
| Daily VaR 95% | 1.5% [1.3%, 1.6%] | 1.5% [1.3%, 1.7%] | 1.3% [1.2%, 1.5%] |
| Daily CVaR 95% | 2.3% [1.8%, 2.9%] | 2.6% [2.0%, 3.5%] | 2.3% [1.8%, 3.0%] |
| Avg monthly one-way turnover | 28.8% | n/a | 2.5% |
| Months beating NIFTY | 50 of 90 (56%, CI 45% to 65%) | | |

Sharpe of the selector minus NIFTY: +0.07 (95% CI -0.56 to +0.60; better in 58% of draws). Selector minus equal weight: -0.26 (-0.86 to +0.21; 15%).

### The six variants

| Variant | US Sharpe | India Sharpe |
|---|---|---|
| N=5, Conservative | 0.26 | 0.21 |
| N=5, Balanced (headline) | 0.49 | 0.39 |
| N=5, Growth | 0.48 | 0.41 |
| N=8, Conservative | 0.30 | 0.43 |
| N=8, Balanced | 0.42 | 0.40 |
| N=8, Growth | 0.50 | 0.55 |

The best variant in both markets is N=8, Growth. Its deflated Sharpe ratio, allowing for six trials, is 0.83 in the US and 0.86 in India. That's the probability that its true Sharpe is above zero once you allow for picking the best of six, and the usual bar is 0.95. So the selector isn't clearly better than cash, let alone equal weight.

## What I conclude about the selector

1. **The selector doesn't beat holding everything equally, in either market.** Its Sharpe is 0.26 to 0.29 below equal weight. That gap isn't significant, but it points the same way in both markets, and the CAGR gap is 5 to 7 points a year.
2. **Against the market it's a wash.** It's slightly behind SPY and slightly ahead of NIFTY. Both differences are far inside their intervals, and the NIFTY comparison is flattered by the missing dividends.
3. **What it does deliver is lower risk.** Volatility and the worst drawdown are lower than the market's in both countries (US -30.0% against -33.7%, India -27.8% against -38.4%), as you'd expect from its risk-aware weighting. The intervals overlap, so even this isn't proven.
4. **It trades a lot for what it gets.** It turns over 29% to 39% of the book a month, against 3% for equal weight. At 15 bps on everything bought and sold (twice the one-way turnover), that costs about 1.4 percentage points a year in the US (2 × 38.7% × 15 bps × 12) and 1.0 in India. That's my arithmetic from the turnover above, not a separate run.

So, in the app, the selector is useful as a quick, explainable shortlist with sane risk numbers. Nothing here supports calling its picks an edge, and the README doesn't.

# Part 2: portfolio methods and reinforcement learning, locked test

## Method

- **Stocks:** the forecast study's 12 US and 12 Indian stocks.
- **Period:** late 2023 to December 2026, the forecast study's locked test dates.
- **Rules:** decide at a close, trade at the next close, 15 bps on everything traded, at most 30% in one stock. Optimizers rebalance monthly. RL agents choose weekly and can hold cash.
- **Covariance:** Ledoit-Wolf, on the past year.
- **Expected returns for max-Sharpe:** the walk-forward 20-session forecasts from [forecast_study.md](forecast_study.md), or 12-month momentum.
- **RL:** trained on data to the end of 2021, best checkpoint picked on 2022 to late 2023, then run once on the test. Five seeds each; the table shows the median.
- **RL settings:** tuned on data before the test (`make tune`): ten settings per agent, trained to 2020, checkpoint picked on 2021, scored from 2022 to the start of the test.
- **Deflated Sharpe:** allows for 31 trials: 9 strategies, 10 RL runs, and the 12 runs scored on this period before tuning.

```bash
make backtest
```

## Results

US, December 2023 to December 2026:

| Strategy | CAGR | Sharpe | Max drawdown | Turnover a year | Deflated Sharpe | Sharpe minus equal weight [95% CI] |
|---|---|---|---|---|---|---|
| Max-Sharpe, GNN-LSTM | 22.1% | 1.33 | -11.8% | 1.9x | 0.69 | +0.05 [-0.63, +0.71] |
| Max-Sharpe, CNN-LSTM | 21.9% | 1.33 | -12.2% | 1.9x | 0.69 | +0.05 [-0.64, +0.70] |
| **Equal weight** | 21.4% | 1.28 | -14.8% | 0.3x | 0.66 | |
| Risk parity | 19.3% | 1.27 | -12.2% | 0.4x | 0.65 | -0.01 [-0.30, +0.34] |
| PPO (seeds 1.14 to 1.26) | 19.7% | 1.23 | -13.8% | 1.8x | 0.63 | -0.05 [-0.13, +0.02] |
| Buy and hold | 19.4% | 1.09 | -16.4% | 0.0x | 0.53 | -0.19 [-0.49, +0.03] |
| Minimum variance | 15.9% | 1.07 | -9.3% | 0.7x | 0.52 | -0.20 [-0.93, +0.53] |
| SPY | 18.1% | 0.87 | -18.8% | | | |
| Max-Sharpe, momentum | 14.5% | 0.71 | -20.9% | 3.1x | 0.29 | -0.56 [-1.33, +0.11] |
| Minimum CVaR | 11.1% | 0.61 | -18.6% | 3.7x | 0.23 | -0.67 [-1.53, +0.15] |
| DQN (seeds -0.23 to 0.75) | 9.6% | 0.43 | -19.3% | 20.9x | 0.15 | **-0.84 [-1.85, -0.03]** |
| Max-Sharpe, ARIMA | 7.4% | 0.31 | -16.9% | 1.8x | 0.10 | **-0.97 [-1.65, -0.40]** |

India, November 2023 to December 2026:

| Strategy | CAGR | Sharpe | Max drawdown | Turnover a year | Deflated Sharpe | Sharpe minus equal weight [95% CI] |
|---|---|---|---|---|---|---|
| NIFTY 50 (price index) | 9.8% | 0.28 | -15.8% | | | |
| **Equal weight** | 9.5% | 0.27 | -22.0% | 0.2x | 0.30 | |
| Buy and hold | 9.2% | 0.24 | -21.8% | 0.0x | 0.29 | -0.02 [-0.13, +0.08] |
| Risk parity | 8.1% | 0.17 | -23.5% | 0.3x | 0.25 | -0.10 [-0.21, +0.02] |
| Minimum CVaR | 8.1% | 0.17 | -25.9% | 4.1x | 0.25 | -0.10 [-0.65, +0.50] |
| Max-Sharpe, GNN-LSTM | 7.0% | 0.09 | -28.0% | 3.1x | 0.20 | -0.18 [-0.64, +0.30] |
| Max-Sharpe, ARIMA | 6.7% | 0.07 | -24.7% | 1.4x | 0.20 | -0.20 [-0.57, +0.22] |
| Max-Sharpe, CNN-LSTM | 6.6% | 0.06 | -28.7% | 3.1x | 0.19 | -0.20 [-0.68, +0.29] |
| PPO (seeds 0.01 to 0.28) | 6.7% | 0.06 | -21.9% | 6.5x | 0.19 | -0.21 [-0.47, +0.08] |
| Max-Sharpe, momentum | 5.4% | -0.01 | -27.6% | 2.4x | 0.16 | -0.27 [-0.82, +0.26] |
| Minimum variance | 4.5% | -0.13 | -28.0% | 0.8x | 0.12 | **-0.39 [-0.74, -0.02]** |
| DQN (seeds -0.80 to -0.11) | 4.2% | -0.35 | -4.5% | 11.0x | 0.06 | -0.62 [-2.03, +0.73] |

Bold differences have an interval that excludes zero, before any correction for testing 20 of them. Sortino and volatility are in [results/strategy_tables.md](results/strategy_tables.md).

## What I conclude

1. **No strategy beats equal weight.** The two that are ahead in the US, both by 0.05, have intervals more than twenty times wider than the gap, and the same two trail equal weight by 0.2 in India.
2. **No deflated Sharpe reaches 0.95.** Not even equal weight's.
3. **RL added nothing, tuned or not.** PPO learned to hold something close to equal weight in the US, and traded much of its return away in India. Tuning moved it from 1.22 to 1.23 in the US and from 0.01 to 0.06 in India. DQN got worse with tuning (0.79 to 0.43, and -0.27 to -0.35): the best of its ten settings before the test was one lucky seed (1.14 in India, against -0.29 for the other). Its US result ranged from -0.23 to 0.75 depending only on the seed.
4. **Better-looking optimization wasn't better.** Minimum CVaR targets the thing people fear most, and in the US its drawdown was worse than equal weight's.

## A bug worth knowing about

My first run had max-Sharpe on the neural forecasts as the best strategy in India (Sharpe 0.37). It was an artifact. In half the months those networks forecast no move at all, so no stock was expected to beat cash and every Sharpe ratio was negative. Maximizing a negative Sharpe picks the *most volatile* stocks, because dividing a loss by more risk makes it look smaller. Those happened to do well. `max_sharpe` now falls back to minimum variance in that case, and the strategy dropped to -0.07 (0.06 after tuning). I fixed it because it was wrong, not because of the result, but I had seen the test results by then.

## Limits and threats to validity

- **Survivorship bias.** The universe is today's curated large caps applied back to 2019. Stocks that were dropped, delisted or merged in between, such as Tata Motors' old listing (which no longer resolves on Yahoo), aren't there. This flatters equal weight most, since it holds all the survivors. That's likely part of why equal weight beats the index in both countries, and it means none of these CAGRs are achievable figures.
- **Point-in-time data.** The selector only uses prices, which are point-in-time. The screening ratios in the main app are current values, so I didn't backtest the fundamental screen at all.
- **Flat risk-free rates.** A constant assumption, not each year's actual rate.
- **Short samples.** 7.4 years for the selector, and only three for Part 2. Three years can't separate strategies whose Sharpe ratios differ by less than about 0.6.
- **Costs are a flat assumption.** 15 bps per unit traded is reasonable for liquid large caps, but it ignores market impact and Indian transaction taxes (STT, stamp duty), which would hurt the high-turnover selector more.
- **Multiple testing beyond the grid.** I tried six variants in Part 1 and thirty-one in Part 2. I haven't counted earlier experiments in the project's history (the August 2026 backtest tried 4 strategies × 2 windows), so the true number of trials is higher.

## Reproduce

```bash
make forecast-study   # Part 2 uses its saved forecasts
make backtest
jupyter nbconvert --execute --to notebook --inplace notebooks/research_report.ipynb
```

The notebook (`notebooks/research_report.ipynb`) draws the equity curves and the forecast study charts from the same result files.
