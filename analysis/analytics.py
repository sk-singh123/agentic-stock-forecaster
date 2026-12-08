import numpy as np
import pandas as pd
from risk.engine import model_risk
from technical_indicators.formulas import compute_all_indicators


def technical(frame):
    indicators = compute_all_indicators(frame)
    values = {k: float(v) if pd.notna(v) else None for k, v in indicators.iloc[-1].items()}
    c = frame.close
    levels = {"support_20": float(frame.low.tail(20).min()), "resistance_20": float(frame.high.tail(20).max()),
              "return_5_sessions": float(c.iloc[-1]/c.iloc[-6]-1) if len(c)>5 else None,
              "return_20_sessions": float(c.iloc[-1]/c.iloc[-21]-1) if len(c)>20 else None,
              "drawdown": float(c.iloc[-1]/c.cummax().iloc[-1]-1)}
    rsi = values["rsi_14"]
    text = ["Support/resistance are the minimum low and maximum high over the latest 20 sessions; they are descriptive levels, not guaranteed barriers."]
    if rsi is not None:
        text.append(f"RSI {rsi:.1f}: {'elevated momentum' if rsi>70 else 'weak momentum' if rsi<30 else 'middle range'}. Overbought/oversold does not guarantee reversal.")
    if values["macd_histogram"] is not None:
        text.append("MACD is above its signal (positive momentum)." if values["macd_histogram"]>0 else "MACD is below its signal (weak momentum).")
    if values["atr_14"] is not None:
        text.append(f"ATR is {values['atr_14']/c.iloc[-1]:.1%} of price: typical daily range, not a loss limit.")
    text.append("Moving averages smooth past prices; Bollinger Bands show a rolling 20-session mean ± two standard deviations, not prediction intervals.")
    return {"indicators": values, "levels": levels, "explanation": " ".join(text), "as_of": str(frame.index[-1].date())}


def correlation(prices):
    returns = prices.pct_change(fill_method=None)
    matrix = returns.corr(min_periods=60)
    counts = returns.notna().astype(int).T @ returns.notna().astype(int)
    return matrix, counts


def risk_analysis(prices, weights, benchmark=None, horizon=20, seed=42):
    returns = prices.pct_change(fill_method=None).dropna().tail(252)
    if len(returns) < 60:
        raise ValueError("Risk requires at least 60 aligned daily returns")
    w = pd.Series(weights).reindex(prices.columns).to_numpy()
    basket = returns @ w
    cov = returns.cov().to_numpy()
    variance = float(w @ cov @ w)
    contribution = w * (cov @ w) / variance if variance > 0 else np.zeros(len(w))
    rows = {}
    for symbol in [*prices.columns, "Weighted basket"]:
        r = basket if symbol == "Weighted basket" else returns[symbol]
        path = pd.Series(np.r_[1, np.cumprod(1+r)], index=pd.date_range("2000-01-01", periods=len(r)+1))
        quantile = float(r.quantile(.05))
        beta = None
        if benchmark is not None:
            joint = pd.concat([r.rename("asset"), benchmark.pct_change(fill_method=None).rename("benchmark")], axis=1).dropna()
            if len(joint)>=60 and joint.benchmark.var()>0:
                beta = float(joint.cov().iloc[0, 1]/joint.benchmark.var())
        rows[symbol] = {"annualized_volatility": float(r.std()*np.sqrt(252)),
                       "annualized_downside": float(np.sqrt(np.mean(np.minimum(r, 0)**2))*np.sqrt(252)),
                       "max_drawdown": float((path/path.cummax()-1).min()),
                       "daily_VaR_95_loss": -quantile, "daily_CVaR_95_loss": -float(r[r<=quantile].mean()), "beta": beta}
        # Forward-looking numbers from the same models the forecasting tab evaluates.
        level = prices[symbol].dropna() if symbol in prices else (1 + (prices.pct_change(fill_method=None).dropna() @ w)).cumprod()
        model = model_risk(level, horizon)
        rows[symbol].update(garch_annualized_volatility=model.get("garch_volatility"),
                            mc_VaR_95_loss=model.get("mc_var_95"), mc_CVaR_95_loss=model.get("mc_cvar_95"),
                            mc_VaR_99_loss=model.get("mc_var_99"), mc_CVaR_99_loss=model.get("mc_cvar_99"))
    # Joint moving-block bootstrap preserves cross-sectional dependence and short serial patterns.
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, len(returns)-4, size=(2000, int(np.ceil(horizon/5))))
    indices = (blocks[:, :, None]+np.arange(5)).reshape(2000, -1)[:, :horizon]
    joint_paths = returns.to_numpy()[indices]
    terminal = np.prod(1+joint_paths, axis=1)-1
    basket_terminal = np.prod(1+joint_paths @ w, axis=1)-1
    scenarios = {}
    for i, symbol in enumerate([*prices.columns, "Weighted basket"]):
        sample = basket_terminal if symbol == "Weighted basket" else terminal[:, i]
        scenarios[symbol] = {"p05_return": float(np.quantile(sample, .05)), "median_return": float(np.median(sample)),
                             "p95_return": float(np.quantile(sample, .95)), "simulated_loss_probability": float(np.mean(sample<0))}
    return {"current": rows, "scenarios": scenarios, "risk_contribution": dict(zip(prices.columns, contribution.tolist())),
            "concentration_HHI": float(np.sum(w*w)), "observations": len(returns), "horizon_sessions": horizon,
            "as_of": str(returns.index[-1].date()), "seed": seed,
            "assumptions": "Daily-close data, not live. Returns and loss measures are fractions; volatility/downside annualized using 252 sessions. VaR/CVaR are historical one-session 95% loss measures; negative losses indicate gains. Drawdown uses the aligned risk window. garch_annualized_volatility is a GARCH(1,1)-t forecast for the horizon; mc_ losses are 10,000 simulated paths over the horizon with GARCH shocks (blank when the history is under 250 sessions or the fit fails). Forward scenarios use 2,000 joint 5-session block bootstrap paths and daily rebalancing to fixed weights, without costs. Probabilities are conditional on this historical resampling model, not calibrated future event probabilities; regime shifts may be worse."}
