"""
Black-Scholes European option prices, Greeks and implied volatility.

This prices an option GIVEN a volatility. It does not forecast the stock: the stock's expected
return doesn't appear in the formula at all. Its use here is to turn the project's volatility
forecasts (GARCH, Monte Carlo) into option prices, and to compare them with the volatility the
option market implies.

Time is in years, rates and volatility are annual and continuously compounded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

TRADING_DAYS = 252
KINDS = ("call", "put")


def _check(spot, strike, years, sigma, kind):
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if np.any(np.asarray(spot) <= 0) or np.any(np.asarray(strike) <= 0):
        raise ValueError("spot and strike must be positive")
    if np.any(np.asarray(years) < 0) or np.any(np.asarray(sigma) < 0):
        raise ValueError("time and volatility can't be negative")


def _d1_d2(spot, strike, years, rate, sigma, dividend):
    sd = sigma * np.sqrt(years)
    d1 = (np.log(spot / strike) + (rate - dividend + 0.5 * sigma ** 2) * years) / sd
    return d1, d1 - sd


def price(spot, strike, years, rate, sigma, dividend=0.0, kind="call"):
    _check(spot, strike, years, sigma, kind)
    sign = 1 if kind == "call" else -1
    forward_s, forward_k = spot * np.exp(-dividend * years), strike * np.exp(-rate * years)
    if np.all(np.asarray(sigma) * np.sqrt(years) == 0):  # no uncertainty left: the option is worth its payoff
        return np.maximum(sign * (forward_s - forward_k), 0.0)
    d1, d2 = _d1_d2(spot, strike, years, rate, sigma, dividend)
    return sign * (forward_s * norm.cdf(sign * d1) - forward_k * norm.cdf(sign * d2))


def greeks(spot, strike, years, rate, sigma, dividend=0.0, kind="call") -> dict[str, float]:
    """Delta, gamma, vega (per 1.00 of volatility), theta (per year) and rho (per 1.00 of rate)."""
    _check(spot, strike, years, sigma, kind)
    if years == 0 or sigma == 0:
        raise ValueError("Greeks need time to expiry and volatility above zero")
    sign = 1 if kind == "call" else -1
    d1, d2 = _d1_d2(spot, strike, years, rate, sigma, dividend)
    df_q, df_r = np.exp(-dividend * years), np.exp(-rate * years)
    return {"delta": float(sign * df_q * norm.cdf(sign * d1)),
            "gamma": float(df_q * norm.pdf(d1) / (spot * sigma * np.sqrt(years))),
            "vega": float(spot * df_q * norm.pdf(d1) * np.sqrt(years)),
            "theta": float(-spot * df_q * norm.pdf(d1) * sigma / (2 * np.sqrt(years))
                           - sign * rate * strike * df_r * norm.cdf(sign * d2)
                           + sign * dividend * spot * df_q * norm.cdf(sign * d1)),
            "rho": float(sign * strike * years * df_r * norm.cdf(sign * d2))}


def implied_volatility(option_price, spot, strike, years, rate, dividend=0.0, kind="call", upper=5.0) -> float:
    """The volatility at which Black-Scholes returns `option_price`. Raises if the price allows arbitrage."""
    _check(spot, strike, years, 0.0, kind)
    if years <= 0:
        raise ValueError("implied volatility needs time to expiry")
    low = price(spot, strike, years, rate, 0.0, dividend, kind)
    high = price(spot, strike, years, rate, upper, dividend, kind)
    if not low < option_price < high:
        raise ValueError(f"option price {option_price:.4f} is outside the no-arbitrage range ({low:.4f}, {high:.4f})")
    return float(brentq(lambda s: price(spot, strike, years, rate, s, dividend, kind) - option_price, 1e-9, upper, xtol=1e-10))


def forecast_volatility(result, horizon: int) -> float:
    """Annualized volatility over `horizon` sessions from a volatility or Monte Carlo ForecastResult."""
    if result.target == "volatility":
        return result.annualized_volatility(horizon)
    if result.target == "price_paths":
        return float(result.samples[:, horizon - 1].std() * np.sqrt(TRADING_DAYS / horizon))
    raise ValueError(f"{result.model} forecasts {result.target}; option pricing needs a volatility")


def price_on_forecast(result, horizon: int, rate: float, strike: float | None = None, dividend=0.0, kind="call") -> dict:
    """Price an option expiring in `horizon` sessions using a model's volatility forecast. Default strike: at the money."""
    sigma = forecast_volatility(result, horizon)
    spot = result.last_price
    strike = spot if strike is None else strike
    args = (spot, strike, horizon / TRADING_DAYS, rate, sigma, dividend, kind)
    return {"model": result.model, "kind": kind, "spot": spot, "strike": strike, "sessions": horizon,
            "volatility": sigma, "price": float(price(*args)), **greeks(*args)}


def monte_carlo_price(spot, strike, years, rate, sigma, dividend=0.0, kind="call", n_paths=100_000, seed=7) -> dict:
    """Simulated price, as a check on the formula. The drift is the risk-free rate, not the stock's past return."""
    _check(spot, strike, years, sigma, kind)
    half = np.random.default_rng(seed).standard_normal((n_paths + 1) // 2)
    z = np.concatenate([half, -half])
    terminal = spot * np.exp((rate - dividend - 0.5 * sigma ** 2) * years + sigma * np.sqrt(years) * z)
    payoff = np.exp(-rate * years) * np.maximum((terminal - strike) * (1 if kind == "call" else -1), 0.0)
    pairs = (payoff[:len(half)] + payoff[len(half):]) / 2
    return {"price": float(pairs.mean()), "standard_error": float(pairs.std(ddof=1) / np.sqrt(len(pairs)))}


def compare_with_market(quotes: pd.DataFrame, spot: float, rate: float, model_volatility: float, dividend=0.0) -> pd.DataFrame:
    """Implied against model volatility for option quotes with columns strike, years, mid, kind.

    The bundled snapshot has no option quotes, so this needs a chain from the user's broker or data vendor.
    Listed US single-stock options are American; for puts and dividend payers the European formula
    understates the price, so implied volatility comes out slightly high.
    """
    out = quotes.copy()

    def iv(row):
        try:
            return implied_volatility(row["mid"], spot, row["strike"], row["years"], rate, dividend, row["kind"])
        except ValueError:
            return np.nan

    out["implied_volatility"] = out.apply(iv, axis=1)
    out["model_volatility"] = model_volatility
    out["implied_minus_model"] = out["implied_volatility"] - model_volatility
    return out
