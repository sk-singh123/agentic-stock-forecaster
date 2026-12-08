# Implied volatility study: does the option market know more than GARCH?

## Short answer

- **They're about equally good.** VIX and India VIX forecast the next month's volatility about as well as GARCH. No difference is significant.
- **Implied is usually too high.** VIX was above the volatility that followed in 85% of windows, by 3.9 points on average. India VIX was above it in 76%, by 2.3 points. That gap is the premium option sellers charge for taking on risk, so implied volatility isn't a plain forecast.
- **In India, GARCH adds nothing to India VIX.** In the US, each tells you something the other doesn't.

All tables: [results/implied_vol.md](results/implied_vol.md).

## How I tested

- **Implied volatility:** VIX and India VIX, the 30-day volatilities implied by S&P 500 and NIFTY 50 option prices.
- **Models:** GARCH, EGARCH, GJR-GARCH, EWMA and rolling standard deviation, fitted to the index itself on prices up to the forecast date.
- **Target:** the index's realized volatility over the next 21 sessions. Windows don't overlap: 82 in the US and 80 in India, from early 2020 to November 2026.
- **Premium removed:** I also scored implied volatility after scaling it by its own past ratio to realized volatility, learned only from windows that had ended.
- **Significance:** Diebold-Mariano on QLIKE, Holm-corrected over 20 tests.

```bash
make implied-vol
```

## Results

QLIKE, lower is better:

| Forecast | US | India |
|---|---|---|
| Implied, raw | -2.497 | **-2.669** |
| Implied, premium removed | -2.486 | -2.594 |
| GARCH | -2.534 | -2.640 |
| GJR-GARCH | **-2.537** | -2.643 |
| EGARCH | -2.453 | -2.623 |
| EWMA | -2.362 | -2.603 |
| Rolling std | -2.038 | -2.465 |

The smallest Holm p-value is 0.33. Removing the premium made implied volatility worse: the first windows contain the crash of March 2020, when realized volatility far exceeded implied, so the correction learned the wrong lesson and held on to it.

![Implied, GARCH and realized volatility](results/implied_vol.png)

### Which one matters, given the other?

Regressing log realized volatility on both:

| Market | R²: implied only / GARCH only / both | Implied, given GARCH | GARCH, given implied |
|---|---|---|---|
| US | 0.50 / 0.47 / 0.53 | 0.68 (p < 0.001) | 0.44 (p = 0.006) |
| India | 0.46 / 0.36 / 0.46 | 0.90 (p = 0.003) | 0.03 (p = 0.946) |

These are in-sample fits, so they describe the past and aren't a test of forecasting.

## Single stocks

There's no history of option prices in the snapshot, so stock-level implied volatility isn't studied here. To compare today's option chain for one US stock with GARCH, on a machine that can reach Yahoo:

```bash
python scripts/option_chain_check.py AAPL
```

The arithmetic is unit-tested. The download hasn't been run.

## Limits

- **About 80 windows per market,** and the March 2020 crash weighs heavily on every score.
- **Indices only.** VIX says nothing about one stock.
- **VIX isn't Black-Scholes at one strike.** It's built from the whole range of strikes, so it's a cleaner average than any single option's volatility.
