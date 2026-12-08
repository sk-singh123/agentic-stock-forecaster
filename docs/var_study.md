# VaR study: how much could the portfolio lose tomorrow?

## Short answer

- **Use filtered historical VaR, with or without the EVT tail.** Its 99% VaR was breached on 0.98% of days on average (1% expected), and it passed every coverage test on all ten portfolios.
- **Don't use a normal tail.** EWMA VaR with normal losses was breached on 2.08% of days at 99%, twice what it promises, and failed on all ten.
- **Plain historical simulation gets the count right and the timing wrong.** Its breaches come in clusters, which is when you least want them.
- **The breach model doesn't beat volatility alone** on the accuracy of its probabilities, in either market. It ranked days better in one comparison out of five, resting on nine days. Adding VIX, India VIX and crude oil didn't change that. I wouldn't act on it.

All tables: [results/var_tables.md](results/var_tables.md).

## How I tested

- **Portfolios:** five allocations (equal weight, minimum variance, risk parity, max-Sharpe on momentum, minimum CVaR) of each market's 12 study stocks, reweighted monthly from past prices only. Ten portfolios in all, but they hold the same stocks, so they're nowhere near ten independent tests.
- **VaR:** every day from January 2020 to December 2026, using returns before that day only. That's 1,739 days in the US and 1,699 in India, including March 2020.
- **Settings:** EWMA decay 0.94, the last 1,000 days (or as many as there are), and an EVT threshold at the 95th percentile. All fixed beforehand in `config/risk.toml`.
- **Breach model:** equal-weight portfolio, refitted quarterly on the past. The headline is the forecast study's locked test period.

Run on 9 December 2026 (Linux, 2 CPUs, Python 3.12.3): 5.1 minutes.

```bash
make var-study
```

## VaR methods

Breach rates are the average and range over the ten portfolios. A failure is a p-value under 0.05; expect about one in twenty by chance.

| Method | 95% VaR (target 5%) | 99% VaR (target 1%) | 99.9% VaR (target 0.1%) |
|---|---|---|---|
| EWMA, normal tail | 5.4% (4.9–6.0) | 2.08% (1.71–2.53) | 0.74% (0.53–1.04) |
| Historical simulation | 4.4% (3.5–5.3) | 0.88% (0.77–0.98) | 0.35% (0.29–0.46) |
| Filtered historical | 5.0% (4.4–5.3) | 1.00% (0.75–1.12) | 0.24% (0.12–0.35) |
| Filtered historical + EVT | 5.0% (4.4–5.2) | 0.98% (0.69–1.12) | 0.20% (0.06–0.29) |
| GARCH + EVT | 4.9% (4.4–5.2) | 0.86% (0.52–0.94) | 0.21% (0.17–0.29) |

Portfolios out of ten that failed each test:

| Method | 95%: Kupiec / Christoffersen | 99%: Kupiec / Christoffersen | 99.9%: Kupiec / Christoffersen |
|---|---|---|---|
| EWMA, normal tail | 0 / 0 | **10 / 10** | **10 / 10** |
| Historical simulation | 3 / **8** | 0 / **5** | **10 / 8** |
| Filtered historical | 0 / 0 | 0 / 0 | 4 / 1 |
| Filtered historical + EVT | 0 / 0 | 0 / 0 | 1 / 0 |
| GARCH + EVT | 0 / 1 | 1 / 0 | 1 / 0 |

Kupiec asks whether the number of breaches is right. Christoffersen (conditional coverage) also asks whether they're spread out.

The equal-weight portfolios at 99%:

| Market | Method | Breaches (expected) | Kupiec p | Independence p | Conditional coverage p |
|---|---|---|---|---|---|
| US | EWMA, normal tail | 36 (17.4) | 0.00 | 0.77 | 0.00 |
| US | Historical simulation | 17 (17.4) | 0.92 | 0.00 | 0.00 |
| US | Filtered historical | 15 (17.4) | 0.56 | 0.12 | 0.25 |
| US | Filtered historical + EVT | 15 (17.4) | 0.56 | 0.12 | 0.25 |
| US | GARCH + EVT | 15 (17.4) | 0.56 | 0.12 | 0.25 |
| India | EWMA, normal tail | 39 (17.0) | 0.00 | 0.91 | 0.00 |
| India | Historical simulation | 15 (17.0) | 0.62 | 0.12 | 0.26 |
| India | Filtered historical | 18 (17.0) | 0.81 | 0.18 | 0.40 |
| India | Filtered historical + EVT | 19 (17.0) | 0.63 | 0.21 | 0.40 |
| India | GARCH + EVT | 16 (17.0) | 0.81 | 0.14 | 0.33 |

![Breach rates](results/var_rates.png)

### What EVT adds

At 95% and 99%, nothing: there's enough data for a plain quantile. At 99.9% it cuts Kupiec failures from four to one. Even so, the 99.9% VaR was breached about twice as often as it should be, and with under two breaches expected in seven years, no method can be trusted or rejected with confidence there. EVT fell back to the plain quantile on 365 days, all early on, when there were fewer than 30 tail observations.

### March 2020

From mid-February to the end of April 2020, with under one 99% breach expected, historical simulation had 8 to 10 in the US. Filtered historical + EVT had 2 or 3. In India it had 3 to 5. Reacting within days is better than reacting within months, but no method saw the first days coming.

## The breach model

The question: will tomorrow's loss be larger than 2%?

| | US | India |
|---|---|---|
| Days over 2%, before the test period | 51 | 27 |
| Days over 2%, in the test period | 9 of 755 | 6 of 755 |
| Could it train? | Yes | Not until May 2025, when it reached the 30-breach minimum. One breach since, so nothing to score |

For losses over 3% it never trained in either market.

Test period, full model against a model that sees only EWMA volatility:

| Market | Loss over | Breaches | AUC: full / volatility | Difference [95% CI] | Brier: full / volatility | Better? (Holm p: AUC, Brier) |
|---|---|---|---|---|---|---|
| US | 1.0% | 55 | 0.59 / 0.52 | +0.08 [-0.03, +0.17] | 0.0672 / 0.0679 | No (1.00, 1.00) |
| US | 1.5% | 15 | 0.62 / 0.45 | +0.17 [-0.12, +0.38] | 0.0195 / 0.0198 | No (1.00, 1.00) |
| US | 2.0% | 9 | 0.76 / 0.35 | +0.42 [+0.29, +0.54] | 0.0130 / 0.0119 | **AUC only** (0.01, 1.00) |
| India | 1.0% | 58 | 0.55 / 0.42 | +0.13 [+0.03, +0.21] | 0.0723 / 0.0725 | No (0.10, 1.00) |
| India | 1.5% | 17 | 0.65 / 0.56 | +0.09 [-0.20, +0.28] | 0.0216 / 0.0223 | No (1.00, 0.24) |

**AUC** is how well it ranks risky days (0.5 is guessing, higher is better). **Brier** is how accurate its probabilities are (lower is better).

The US 2% row is significant, and I still don't believe it, for four reasons:

1. **It's nine days, and four of them are one episode.** The April 2025 sell-off supplied four of the nine breaches. On the first of those, the day a warning would have been worth something, the model saw an ordinary day: its risk ranked 50th out of 100. It spotted the later ones after the fall had begun.
2. **The comparison flatters it.** Volatility alone scored 0.35, worse than guessing.
3. **Its probabilities were no better.** Flagging days above 10%, it caught 2 of 9 breaches with 14 false alarms, and returns on flagged days were no worse than on others.
4. **It doesn't replicate** at 1% or 1.5%, or in India.

### Did VIX, India VIX and oil help?

I first ran this without them (they weren't in the snapshot), then added them and re-ran. Same days, full model:

| Market | Loss over | AUC: without / with | Brier: without / with |
|---|---|---|---|
| US | 1.0% | 0.58 / 0.59 | 0.0735 / 0.0672 |
| US | 1.5% | 0.65 / 0.62 | 0.0193 / 0.0195 |
| US | 2.0% | 0.78 / 0.76 | 0.0133 / 0.0130 |
| India | 1.0% | 0.50 / 0.55 | 0.0737 / 0.0723 |
| India | 1.5% | 0.67 / 0.65 | 0.0216 / 0.0216 |

A little better calibrated, no better at ranking, and the conclusion is the same. The model does use them: VIX is now its second most important input in the US. Volatility estimated from the portfolio's own returns already carries most of what VIX knows.

### Calibration

Calibration did work. It cut the US Brier score from 0.135 to 0.013, because the raw scores are far too high by design (the training weights breaches up).

### VaR from the breach model

99% VaR on the test period, against Method 2:

| Method | US breach rate (Kupiec p) | India breach rate (Kupiec p) |
|---|---|---|
| Filtered historical + EVT | 1.32% (0.39) | 1.32% (0.39) |
| Gradient-boosted quantile | 1.46% (0.24) | 1.06% (0.87) |
| Classifiers at several thresholds | 2.62% (0.00), with no answer on 106 of 755 days | 1.74% (0.18), with no answer on 353 of 755 days |

The quantile model matches Method 2, and is more complicated. The classifier version isn't usable.

## Limits

- **Where the macro data comes from.** VIX (Cboe) and crude oil (EIA spot WTI, not the future) come from public datasets on GitHub. India VIX is Yahoo's series from a public research repository; a second, independent copy matched it on all 4,155 shared days. Sources and hashes are in the snapshot's manifest. The oil price of 20 April 2020, which was negative, is skipped.
- **I'd seen the test results** when I added these series. They were in the plan from the start, and nothing else changed.
- **Volume is relative to each stock's own average,** because there are no point-in-time share counts. Three Indian sessions have missing volume for some stocks.
- **Survivorship:** today's large caps. Stocks that collapsed and were dropped aren't here, so true tail risk is worse.
- **Few big losses,** which no amount of modelling fixes.
