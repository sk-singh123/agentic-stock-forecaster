"""
Method 2: EWMA volatility, filtered historical VaR, and an extreme-value tail.

For a daily return series r:
  1. sigma_t^2 = decay * sigma_{t-1}^2 + (1 - decay) * r_{t-1}^2, seeded with the variance of the first
     30 returns. sigma_t uses returns up to t-1 only, so it's a forecast for day t.
  2. z_t = r_t / sigma_t strips out the changing volatility.
  3. Filtered historical VaR = -(empirical quantile of z) * sigma_t.
  4. The far tail has too few points for an empirical quantile (0.1% of 1000 days is one day), so a
     Generalized Pareto Distribution is fitted to standardized losses above a threshold (peaks over
     threshold) and the quantile read off that. With too few exceedances, xi >= 1, or a failed fit, it
     falls back to the empirical quantile and says so.

VaR and expected shortfall are positive fractions, as in risk/metrics.py: 0.03 is a 3% loss.
"""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

SEED_WINDOW = 30
MIN_HISTORY = 250
METHODS = ("ewma_normal", "historical", "fhs", "fhs_evt", "garch_evt")
METHOD_LABELS = {"ewma_normal": "EWMA, normal tail", "historical": "Historical simulation",
                 "fhs": "Filtered historical", "fhs_evt": "Filtered historical + EVT", "garch_evt": "GARCH + EVT"}


@lru_cache(maxsize=1)
def risk_config() -> dict:
    return tomllib.loads((Path(__file__).resolve().parents[1] / "config/risk.toml").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class VaRConfig:
    decay: float = 0.94
    window: int = 1000
    threshold_quantile: float = 0.95
    min_exceedances: int = 30
    alphas: tuple[float, ...] = (0.05, 0.01, 0.001)

    def __post_init__(self):
        if not 0 < self.decay < 1 or not 0.5 < self.threshold_quantile < 1:
            raise ValueError("decay must be in (0, 1) and threshold_quantile in (0.5, 1)")

    @classmethod
    def load(cls) -> "VaRConfig":
        values = risk_config()["var"]
        return cls(**{**values, "alphas": tuple(values["alphas"])})


def ewma_sigma(returns: np.ndarray, decay: float = 0.94) -> np.ndarray:
    """One value per day plus one for tomorrow: out[t] forecasts day t from returns before t.

    The first 30 values are NaN, because the seed uses those 30 returns.
    """
    r = np.asarray(returns, dtype=float)
    if len(r) < SEED_WINDOW:
        raise ValueError(f"need at least {SEED_WINDOW} returns to seed the EWMA")
    variance = np.full(len(r) + 1, np.nan)
    variance[SEED_WINDOW] = np.var(r[:SEED_WINDOW], ddof=1)
    for t in range(SEED_WINDOW + 1, len(r) + 1):
        variance[t] = decay * variance[t - 1] + (1 - decay) * r[t - 1] ** 2
    return np.sqrt(variance)


@dataclass
class TailFit:
    """Generalized Pareto fit to standardized losses above u."""
    xi: float | None
    beta: float | None
    u: float
    n: int
    n_exceedances: int
    fallback: bool = False
    reason: str | None = None
    losses: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)

    def _empirical(self, p: float) -> tuple[float, float]:
        q = float(np.quantile(self.losses, p))
        return q, float(self.losses[self.losses >= q].mean())

    def quantile(self, p: float) -> float:
        """The loss exceeded with probability 1 - p."""
        return self.quantile_and_es(p)[0]

    def quantile_and_es(self, p: float) -> tuple[float, float]:
        ratio = self.n / max(self.n_exceedances, 1) * (1 - p)
        if self.fallback or ratio > 1:  # ratio > 1: the quantile sits below the threshold, so there's data for it
            return self._empirical(p)
        if abs(self.xi) < 1e-6:
            q = self.u - self.beta * np.log(ratio)
        else:
            q = self.u + self.beta / self.xi * (ratio ** -self.xi - 1)
        es = (q + self.beta - self.xi * self.u) / (1 - self.xi)
        return float(q), float(max(es, q))

    def as_dict(self) -> dict:
        return {"xi": self.xi, "beta": self.beta, "u": self.u, "n": self.n, "n_exceedances": self.n_exceedances,
                "fallback": self.fallback, "reason": self.reason}


def fit_tail(losses: np.ndarray, threshold_quantile: float = 0.95, min_exceedances: int = 30) -> TailFit:
    losses = np.asarray(losses, dtype=float)
    losses = losses[np.isfinite(losses)]
    u = float(np.quantile(losses, threshold_quantile))
    excess = losses[losses > u] - u
    fit = TailFit(None, None, u, len(losses), len(excess), losses=losses)
    if len(excess) < min_exceedances:
        fit.fallback, fit.reason = True, f"only {len(excess)} tail observations; at least {min_exceedances} needed"
        return fit
    try:
        xi, _, beta = stats.genpareto.fit(excess, floc=0)
    except Exception as exc:  # noqa: BLE001 - any optimizer failure means the empirical quantile
        fit.fallback, fit.reason = True, f"tail fit failed ({type(exc).__name__})"
        return fit
    fit.xi, fit.beta = float(xi), float(beta)
    if not np.isfinite([xi, beta]).all() or beta <= 0:
        fit.fallback, fit.reason = True, "tail fit returned unusable parameters"
    elif xi >= 1:
        fit.fallback, fit.reason = True, f"fitted tail is too heavy for expected shortfall to exist (xi = {xi:.2f})"
    return fit


def _normal(alpha: float) -> tuple[float, float]:
    z = stats.norm.ppf(1 - alpha)
    return float(z), float(stats.norm.pdf(z) / alpha)


def _empirical(losses: np.ndarray, alpha: float) -> tuple[float, float]:
    q = float(np.quantile(losses, 1 - alpha))
    return q, float(losses[losses >= q].mean())


def garch_sigma(returns: np.ndarray, refit_every: int = 21, start: int = MIN_HISTORY) -> np.ndarray:
    """GARCH(1,1)-t volatility in the same layout as ewma_sigma(). Parameters are re-estimated every `refit_every`
    sessions from returns before that day; between refits the recursion runs on with them fixed."""
    import warnings

    from arch import arch_model

    r = np.asarray(returns, dtype=float) * 100
    out = np.full(len(r) + 1, np.nan)
    variance = None
    for t in range(start, len(r) + 1):
        if (t - start) % refit_every == 0 or variance is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted = arch_model(r[:t], mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off")
            omega, alpha, beta = (fitted.params[k] for k in ("omega", "alpha[1]", "beta[1]"))
            in_sample = np.asarray(fitted.conditional_volatility) ** 2
            if variance is None:
                out[SEED_WINDOW:t] = np.sqrt(in_sample[SEED_WINDOW:]) / 100  # standardizes the first window only
            variance = in_sample[-1]
            variance = omega + alpha * r[t - 1] ** 2 + beta * variance
        else:
            variance = omega + alpha * r[t - 1] ** 2 + beta * variance
        out[t] = np.sqrt(variance) / 100
    return out


def estimate(returns: np.ndarray, sigma: np.ndarray, method: str, config: VaRConfig, tail: TailFit | None = None) -> dict:
    """Tomorrow's VaR and ES by one method. `returns` ends today; sigma has one more element, for tomorrow."""
    r = np.asarray(returns, dtype=float)[-config.window:]
    out = {}
    if method == "historical":
        for a in config.alphas:
            out[a] = _empirical(-r, a)
        return {a: {"var": v, "es": max(v, e)} for a, (v, e) in out.items()}
    tomorrow = sigma[-1]
    if method == "ewma_normal":
        return {a: {"var": tomorrow * _normal(a)[0], "es": tomorrow * _normal(a)[1]} for a in config.alphas}
    z = r / sigma[:-1][-config.window:]
    losses = -z[np.isfinite(z)]
    for a in config.alphas:
        if method == "fhs":
            q, es = _empirical(losses, a)
        else:
            q, es = (tail or fit_tail(losses, config.threshold_quantile, config.min_exceedances)).quantile_and_es(1 - a)
        out[a] = {"var": q * tomorrow, "es": max(q, es) * tomorrow}
    return out


def rolling_var(returns: pd.Series, methods=METHODS, config: VaRConfig | None = None, start: int = MIN_HISTORY,
                tail_refit_every: int = 5) -> pd.DataFrame:
    """Out-of-sample VaR and ES for every day from row `start`, each from returns before that day.

    Columns: return, sigma, then var_<method>_<alpha> and es_<method>_<alpha>; evt_fallback marks days the
    filtered + EVT method used the empirical quantile. The tail is re-estimated every `tail_refit_every` days.
    """
    config = config or VaRConfig.load()
    r = returns.to_numpy(dtype=float)
    if len(r) <= start:
        raise ValueError(f"need more than {start} returns, got {len(r)}")
    if not np.isfinite(r).all():
        raise ValueError("returns contain missing values")
    sigmas = {"ewma": ewma_sigma(r, config.decay)}
    if "garch_evt" in methods:
        sigmas["garch"] = garch_sigma(r, start=min(start, MIN_HISTORY))
    tails: dict[str, TailFit] = {}
    rows = []
    for t in range(start, len(r)):
        row = {"return": r[t], "sigma": sigmas["ewma"][t]}
        for method in methods:
            sigma = sigmas["garch" if method == "garch_evt" else "ewma"][:t + 1]
            if method.endswith("_evt") and ((t - start) % tail_refit_every == 0 or method not in tails):
                z = r[:t][-config.window:] / sigma[:-1][-config.window:]
                tails[method] = fit_tail(-z, config.threshold_quantile, config.min_exceedances)
            for a, e in estimate(r[:t], sigma, method, config, tails.get(method)).items():
                row[f"var_{method}_{a:g}"], row[f"es_{method}_{a:g}"] = e["var"], e["es"]
        if "fhs_evt" in tails:
            row["evt_fallback"] = tails["fhs_evt"].fallback
        rows.append(row)
    return pd.DataFrame(rows, index=returns.index[start:])


def exceptions_table(rolling: pd.DataFrame, method: str = "fhs_evt", alpha: float = 0.01) -> pd.DataFrame:
    """Date, return, VaR and whether the loss was larger than the VaR."""
    var = rolling[f"var_{method}_{alpha:g}"]
    return pd.DataFrame({"return": rolling["return"], "var": var, "breach": rolling["return"] < -var})


def current_var(returns: pd.Series, config: VaRConfig | None = None, methods=METHODS) -> dict:
    """Tomorrow's VaR and ES by every method, plus the tail fit. A method that fails is reported, not guessed."""
    config = config or VaRConfig.load()
    r = returns.to_numpy(dtype=float)
    if len(r) < MIN_HISTORY:
        raise ValueError(f"VaR needs at least {MIN_HISTORY} daily returns, got {len(r)}")
    sigma = ewma_sigma(r, config.decay)
    z = r[-config.window:] / sigma[:-1][-config.window:]
    tail = fit_tail(-z, config.threshold_quantile, config.min_exceedances)
    if tail.fallback:
        logger.warning("EVT tail not used: %s", tail.reason)
    estimates, failed = {}, {}
    for method in methods:
        try:
            s = garch_sigma(r, start=len(r)) if method == "garch_evt" else sigma
            estimates[method] = {f"{a:g}": e for a, e in
                                 estimate(r, s, method, config, tail if method == "fhs_evt" else None).items()}
        except Exception as exc:  # noqa: BLE001
            failed[method] = f"{type(exc).__name__}: {exc}"[:160]
    # Cross-check on the ES formula: the average standardized loss beyond the 99% VaR, scaled to tomorrow.
    beyond = -z[np.isfinite(z)]
    beyond = beyond[beyond >= tail.quantile(0.99)]
    return {"sigma_daily": float(sigma[-1]), "sigma_annual": float(sigma[-1] * np.sqrt(252)), "estimates": estimates,
            "failed": failed, "evt": tail.as_dict(),
            "es_99_sample_mean": float(beyond.mean() * sigma[-1]) if len(beyond) else None, "observations": len(r)}


def filtered_scenarios(returns: pd.DataFrame, decay: float = 0.94, window: int = 1000) -> np.ndarray:
    """(days, stocks) return scenarios for tomorrow: each past day's standardized returns at today's volatility.

    Days are kept whole, so the stocks still move together as they did. This is what min_cvar() optimizes over.
    """
    values = returns.dropna().to_numpy()
    out = []
    for column in values.T:
        sigma = ewma_sigma(column, decay)
        out.append((column / sigma[:-1])[SEED_WINDOW:] * sigma[-1])
    return np.column_stack(out)[-window:]
