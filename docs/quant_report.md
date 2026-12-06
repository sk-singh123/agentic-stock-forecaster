# Does the app's stock selection add anything? A walk-forward check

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
- **Sharpe and Sortino use a zero risk-free rate.**

Command, run on 6 Dec 2026 (Linux, 2 vCPU, Python 3.12.13), 112 s for both markets:

```bash
python -m research.portfolio_backtest
```

## Results

### US, 2019-07-02 to 2026-12-04

| Metric | Selector (N=5, Balanced, cap 30%) | SPY | Equal weight (47 stocks) |
|---|---|---|---|
| CAGR | 11.6% [-0.5%, 23.7%] | 14.5% [-0.5%, 29.8%] | 18.6% [3.3%, 33.7%] |
| Volatility | 17.2% [13.7%, 21.9%] | 19.7% [15.9%, 24.2%] | 19.0% [14.8%, 23.9%] |
| Sharpe | 0.72 [0.07, 1.47] | 0.79 [0.09, 1.55] | 1.00 [0.26, 1.82] |
| Sortino | 1.02 [0.10, 2.13] | 1.11 [0.12, 2.35] | 1.41 [0.35, 2.76] |
| Max drawdown | -30.0% [-48.5%, -13.8%] | -33.7% [-54.1%, -15.5%] | -35.2% [-51.5%, -13.7%] |
| Calmar | 0.39 [-0.01, 1.48] | 0.43 [-0.01, 1.69] | 0.53 [0.08, 2.14] |
| Daily VaR 95% | 1.5% [1.3%, 1.9%] | 1.8% [1.5%, 2.1%] | 1.6% [1.4%, 1.9%] |
| Daily CVaR 95% | 2.5% [1.9%, 3.4%] | 3.0% [2.3%, 3.9%] | 2.8% [2.1%, 3.8%] |
| Avg monthly one-way turnover | 38.7% | n/a | 2.9% |
| Months beating SPY | 43 of 90 (48%, CI 38% to 58%) | | |

Sharpe of the selector minus SPY: -0.07 (95% CI -0.65 to +0.49; the selector is better in 40% of bootstrap draws). Selector minus equal weight: -0.27 (-0.89 to +0.23; 16%).

### India, 2019-07-02 to 2026-12-04

| Metric | Selector (N=5, Balanced, cap 30%) | NIFTY 50 (^NSEI) | Equal weight (25 stocks) |
|---|---|---|---|
| CAGR | 12.3% [-1.2%, 27.4%] | 11.2% [-3.7%, 27.5%] | 16.7% [2.6%, 31.9%] |
| Volatility | 16.8% [14.1%, 20.3%] | 17.6% [14.1%, 21.8%] | 15.8% [12.8%, 19.5%] |
| Sharpe | 0.78 [0.02, 1.59] | 0.69 [-0.09, 1.60] | 1.06 [0.24, 1.99] |
| Sortino | 1.14 [0.03, 2.52] | 0.95 [-0.11, 2.44] | 1.50 [0.32, 3.03] |
| Max drawdown | -27.8% [-50.9%, -15.3%] | -38.4% [-59.5%, -14.5%] | -32.8% [-49.4%, -12.4%] |
| Calmar | 0.44 [-0.02, 1.52] | 0.29 [-0.06, 1.64] | 0.51 [0.06, 2.24] |
| Daily VaR 95% | 1.5% [1.3%, 1.6%] | 1.5% [1.3%, 1.7%] | 1.3% [1.2%, 1.5%] |
| Daily CVaR 95% | 2.3% [1.8%, 2.9%] | 2.6% [2.0%, 3.5%] | 2.3% [1.8%, 3.0%] |
| Avg monthly one-way turnover | 28.8% | n/a | 2.5% |
| Months beating NIFTY | 50 of 90 (56%, CI 45% to 65%) | | |

Sharpe of the selector minus NIFTY: +0.08 (95% CI -0.55 to +0.61; better in 60% of draws). Selector minus equal weight: -0.29 (-0.89 to +0.19; 13%).

### The six variants

| Variant | US Sharpe | India Sharpe |
|---|---|---|
| N=5, Conservative | 0.50 | 0.61 |
| N=5, Balanced (headline) | 0.72 | 0.78 |
| N=5, Growth | 0.68 | 0.77 |
| N=8, Conservative | 0.55 | 0.85 |
| N=8, Balanced | 0.67 | 0.81 |
| N=8, Growth | 0.71 | 0.94 |

The best variant's Deflated Sharpe ratio, for six trials, is 0.95 in the US (best: N=5, Balanced) and 0.98 in India (best: N=8, Growth). Daily returns have fat tails (kurtosis 16 to 18) and slight negative skew, and the DSR accounts for both. Read it carefully, though. It says the best variant's Sharpe is probably above zero even after picking the best of six. It doesn't compare against the market or equal weight. Above zero, before any risk-free rate, is a low bar for long-only large caps from 2019 to 2026.

## What I conclude

1. **The selector doesn't beat holding everything equally, in either market.** Its Sharpe is 0.27 to 0.29 below equal weight. That gap isn't significant, but it points the same way in both markets, and the CAGR gap is 5 to 7 points a year.
2. **Against the market it's a wash.** It's slightly behind SPY and slightly ahead of NIFTY. Both differences are far inside their intervals, and the NIFTY comparison is flattered by the missing dividends.
3. **What it does deliver is lower risk.** Volatility and the worst drawdown are lower than the market's in both countries (US -30.0% against -33.7%, India -27.8% against -38.4%), as you'd expect from its risk-aware weighting. The intervals overlap, so even this isn't proven.
4. **It trades a lot for what it gets.** It turns over 29% to 39% of the book a month, against 3% for equal weight. At 15 bps on everything bought and sold (twice the one-way turnover), that costs about 1.4 percentage points a year in the US (2 × 38.7% × 15 bps × 12) and 1.0 in India. That's my arithmetic from the turnover above, not a separate run.

So, in the app, the selector is useful as a quick, explainable shortlist with sane risk numbers. Nothing here supports calling its picks an edge, and the README doesn't.

## Limits and threats to validity

- **Survivorship bias.** The universe is today's curated large caps applied back to 2019. Stocks that were dropped, delisted or merged in between, such as Tata Motors' old listing (which no longer resolves on Yahoo), aren't there. This flatters equal weight most, since it holds all the survivors. That's likely part of why equal weight beats the index in both countries, and it means none of these CAGRs are achievable figures.
- **Point-in-time data.** The selector only uses prices, which are point-in-time. The screening ratios in the main app are current values, so I didn't backtest the fundamental screen at all.
- **Zero risk-free rate.** Subtracting a T-bill rate would lower every Sharpe. India's would fall more, since its rates are higher. The comparisons between the three portfolios would barely move, because all three would shift by the same amount.
- **One period.** About 7.4 years that include the 2020 crash and recovery. Ninety monthly decisions are not many.
- **Costs are a flat assumption.** 15 bps per unit traded is reasonable for liquid large caps, but it ignores market impact and Indian transaction taxes (STT, stamp duty), which would hurt the high-turnover selector more.
- **Multiple testing beyond the grid.** I tried six variants here. I haven't counted earlier experiments in the project's history (the August 2026 backtest tried 4 strategies × 2 windows), so the true number of trials is higher than six.

## Reproduce

```bash
python -m research.portfolio_backtest           # writes research/results/portfolio_backtest.json
jupyter nbconvert --execute --to notebook --inplace notebooks/research_report.ipynb
```

The notebook (`notebooks/research_report.ipynb`) draws the equity curves and the forecast study charts from the same result files.
