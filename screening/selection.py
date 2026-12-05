"""Deterministic risk-aware ranks and greedy diversification."""
import numpy as np
import pandas as pd
from config.market_universe import candidates_for, sectors_for
from portfolio.constrained import bounds, allocate

PERIODS = {"5 years": 60, "3 years": 36, "1 year": 12, "6 months": 6}


def candidates(country, sectors):
    if not sectors or not set(sectors).issubset(sectors_for(country)):
        raise ValueError("Choose valid sectors for the country")
    result = {}
    for sector in sorted(set(sectors)):
        for symbol in candidates_for(country, sector):
            result.setdefault(symbol, sector)
    return result


def performance(series):
    r = series.pct_change(fill_method=None).dropna()
    years = (series.index[-1] - series.index[0]).days / 365.25
    total = float(series.iloc[-1] / series.iloc[0] - 1)
    return {"total_return": total, "annualized_return": (1 + total) ** (1 / years) - 1,
            "annualized_volatility": float(r.std() * np.sqrt(252)),
            "annualized_downside": float(np.sqrt(np.mean(np.minimum(r, 0) ** 2)) * np.sqrt(252)),
            "max_drawdown": float((series / series.cummax() - 1).min()),
            "start": str(series.index[0].date()), "end": str(series.index[-1].date()), "observations": len(series)}


def select(prices, country, sectors, periods, n, cap, preference, as_of=None):
    bounds(n, cap)
    eligible = candidates(country, sectors)
    if not periods or not set(periods).issubset(PERIODS):
        raise ValueError("Choose at least one historical period")
    if preference not in {"Conservative", "Balanced", "Growth"}:
        raise ValueError("Unknown risk preference")
    as_of = pd.Timestamp(as_of or prices.index.max()).normalize()
    metrics, excluded = {}, {}
    for symbol in eligible:
        if symbol not in prices:
            excluded[symbol] = "No history available"
            continue
        s = prices[symbol].dropna().sort_index()
        s = s[~s.index.duplicated(keep="last")]
        s = s.loc[s.index <= as_of]
        if s.empty or not np.isfinite(s).all() or (s <= 0).any() or (as_of - s.index[-1]).days > 7:
            excluded[symbol] = "Missing, invalid, or stale daily prices"
            continue
        measures = {}
        for period in periods:
            start = as_of - pd.DateOffset(months=PERIODS[period])
            window = s.loc[s.index >= start]
            if window.empty or (window.index[0] - start).days > 7 or len(window) < 0.85 * PERIODS[period] * 21:
                break
            measures[period] = performance(window)
        if len(measures) != len(periods):
            excluded[symbol] = "Insufficient history for all requested periods; shorten periods or broaden sectors"
        else:
            metrics[symbol] = measures
    if len(metrics) < n:
        raise ValueError(f"Requested {n} distinct stocks; only {len(metrics)} eligible. Broaden sectors, shorten periods, collect history, or lower N. Exclusions: {excluded}")
    scores = pd.Series(0.0, index=sorted(metrics))
    return_weight = {"Conservative": .25, "Balanced": .45, "Growth": .65}[preference]
    for period in periods:
        table = pd.DataFrame({s: metrics[s][period] for s in scores.index}).T
        reward = table.annualized_return.astype(float).rank(pct=True)
        safety = sum((-table[key].astype(float)).rank(pct=True) for key in
                     ("annualized_volatility", "annualized_downside")) + table.max_drawdown.astype(float).rank(pct=True)
        scores += (return_weight * reward + (1-return_weight) * safety / 3) / len(periods)
    consistency = pd.Series({s: np.std([metrics[s][p]["annualized_return"] for p in periods]) for s in scores.index})
    scores -= .1 * consistency.rank(pct=True)
    longest = max(PERIODS[p] for p in periods)
    returns = prices.loc[(prices.index >= as_of - pd.DateOffset(months=longest)) & (prices.index <= as_of), scores.index].pct_change(fill_method=None)
    corr = returns.corr(min_periods=100)
    selected, reasons = [], {}
    while len(selected) < n:
        adjusted = {}
        for s in scores.index.difference(selected):
            correlation_penalty = max([max(0, corr.loc[s, x]) if pd.notna(corr.loc[s, x]) else 1 for x in selected] or [0])
            sector_penalty = sum(eligible[s] == eligible[x] for x in selected) / max(1, len(selected))
            adjusted[s] = scores[s] - .15 * correlation_penalty - .1 * sector_penalty
        chosen = sorted(adjusted, key=lambda s: (-adjusted[s], s))[0]
        selected.append(chosen)
        reasons[chosen] = f"Risk/return rank {scores[chosen]:.3f}; diversification-adjusted score {adjusted[chosen]:.3f}; {eligible[chosen]}."
    aligned = returns[selected].dropna()
    if len(aligned) < 100:
        raise ValueError("Fewer than 100 aligned return observations; collect overlapping history")
    weights, warning = allocate(aligned, cap, preference)
    return {"symbols": selected, "weights": weights.to_dict(), "metrics": {s: metrics[s] for s in selected},
            "sectors": {s: eligible[s] for s in selected}, "reasons": reasons, "excluded": excluded,
            "warning": warning, "aligned_observations": len(aligned)}
