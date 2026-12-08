# The models

What each model forecasts, what it assumes, and how it fails. Measured results are in [forecast_study.md](forecast_study.md), [var_study.md](var_study.md) and [quant_report.md](quant_report.md).

Every forecaster has the same interface (`forecasting/models/base.py`): `fit(history)`, then `predict(horizon)`. They work on log returns or variance, never raw prices. Models are compared only with others that forecast the same thing. `config/models.toml` switches them on and off.

## Returns: which way, and how far

| Model | What it does | Assumes | Fails when |
|---|---|---|---|
| `naive` | The price stays where it is. The benchmark for this group | Returns average zero | There's a steady trend, which it ignores |
| `arima` | ARMA(p, q) plus a constant on log returns, with the order picked by approximate AIC on the training window | Returns depend linearly on recent returns, and volatility is constant | Nearly always, for large caps: there's almost no linear pattern to find, so it adds noise at one day and a drift beyond that. Its intervals are too wide in calm markets |
| `cnn_lstm` | Convolutions over 40 days of returns, volatility, volume and RSI, then an LSTM encoder and decoder. One small network (about 3,300 weights) for all stocks in a market | The same patterns hold across stocks and over time | There's more noise than signal. Here it learned only "prices rise, volatile ones more" |
| `gnn_lstm` | An LSTM per stock, then a graph convolution over the rolling correlation graph, then an LSTM decoder. One network for the market | A stock's neighbours carry information about its future | Correlation says stocks move together now, not that one leads another. Here it matched `cnn_lstm` almost exactly |

Both networks start out as the naive forecast (the output layer is initialized to zero), and early stopping can leave them there. In the study that happened in about one in six fits.

## Volatility: how much it may move

| Model | What it does | Assumes | Fails when |
|---|---|---|---|
| `rolling_std` | The last 60 days' variance. Baseline | The near future is like the last three months | Volatility has just changed |
| `ewma` | Exponentially weighted variance, decay 0.94. Baseline | Recent days matter most, and volatility has no long-run level | After a shock: it expects the spike to last |
| `arch` | Today's variance depends on the last 1 to 5 squared returns | Shocks fade within a few days | Volatility stays high for weeks, which it usually does |
| `garch` | GARCH(1,1): shocks fade gradually back to a long-run level | That level is stable, and up and down moves matter equally | There's a regime change, or a one-off gap such as earnings |
| `egarch`, `gjr_garch` | GARCH where falls can raise volatility more than rises | The asymmetry is stable | Extra parameters are poorly estimated on short histories |

All four ARCH-family models use Student-t shocks. EGARCH has no closed form past one day, so its longer forecasts are simulated.

## Distribution: what range is plausible

| Model | What it does | Assumes | Fails when |
|---|---|---|---|
| `mc_gbm` | 10,000 geometric Brownian motion paths | Normal returns, constant volatility | In the tail. Its 99% VaR was breached about twice as often as it should have been |
| `mc_gbm_garch` | The same, with GARCH-simulated shocks | GARCH's assumptions | Volatility jumps in a way GARCH hasn't seen |
| `mc_bootstrap` | Resamples 5-day blocks of the stock's own past returns | The past three years contain the kind of days to come | Something worse than the window happens: it can't simulate a crash it hasn't seen |

The median path is the past average drift, not a price prediction.

## Portfolio VaR (`risk/`)

| Model | What it does | Assumes | Fails when |
|---|---|---|---|
| EWMA, normal tail | 0.94-decay volatility times a normal quantile | Normal returns | Past 95%: real tails are fatter |
| Historical simulation | A quantile of the last 1,000 returns | The past four years are like tomorrow | Volatility changes. It reacts weeks late |
| Filtered historical | Historical simulation on returns divided by EWMA volatility | Shape is stable even when scale isn't | 0.1%: that's one day in 1,000 |
| Filtered historical + EVT | The same, with a Generalized Pareto tail | The tail follows one smooth law beyond the 95th percentile | Under 30 tail points, when it falls back to the empirical quantile and says so |
| GARCH + EVT | The same, with GARCH volatility | As above | As above |
| Breach model | Gradient-boosted probability of losing over 2% tomorrow | Big losses have warning signs | Breaches are too rare to learn from. It refuses to train on fewer than 30 |

## Pricing and portfolios (not forecasters)

**Black-Scholes** (`pricing/black_scholes.py`) prices an option given a volatility. The stock's expected return isn't in the formula, so it can't forecast a price. It assumes constant volatility and European exercise; listed US stock options are American. At index level, [implied_vol_study.md](implied_vol_study.md) compares the models with VIX and India VIX. For one US stock, `python scripts/option_chain_check.py AAPL` compares today's option prices with GARCH; it needs Yahoo.

**Mean-variance** (`portfolio/optimizer.py`): minimum variance, risk parity, maximum Sharpe, minimum CVaR and the efficient frontier, with Ledoit-Wolf covariance. Maximum Sharpe is only as good as the expected returns it's given, and it bets hardest on the ones that are most wrong.

**Reinforcement learning** (`rl/`): PPO sets weights directly, and DQN picks among five ready-made portfolios. Each is rewarded for risk-adjusted return after costs. They learn from one history of about four years, so they can memorize it, and results change with the random seed.
