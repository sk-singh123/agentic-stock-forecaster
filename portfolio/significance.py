"""
Statistical significance testing for backtest results — turns "strategy A
had a higher Sharpe than strategy B" from ONE OBSERVED PATH into a
confidence interval / a defensible claim about whether the difference is
distinguishable from noise.

WHY BLOCK BOOTSTRAP, NOT NAIVE I.I.D. RESAMPLING: daily financial returns
exhibit volatility clustering and short-horizon autocorrelation (a calm day
tends to follow a calm day; a crash day tends to be followed by more
volatility, not independent noise). A naive i.i.d. bootstrap — resampling
individual days with replacement — destroys that structure and tends to
UNDERSTATE the true uncertainty in Sharpe/CAGR estimates. The standard fix
(Politis & Romano's stationary/moving block bootstrap) resamples contiguous
BLOCKS of days instead of individual days, preserving short-range
dependence within each block. `block_size` defaults to 20 (roughly one
trading month) as a reasonable default, not a rigorously optimized choice —
see `bootstrap_sharpe_ci`'s docstring for how to reason about changing it.

WHY PAIRED (not independent) bootstrapping for strategy comparisons:
two strategies backtested over the SAME historical period share the same
underlying market conditions on any given day — their returns are
correlated, not independent. `paired_bootstrap_comparison` resamples the
SAME block start-indices for both return series in each replicate, so the
comparison respects that shared-market-conditions structure rather than
treating the two strategies as if they'd been tested on independent worlds.

MULTIPLE-COMPARISON WARNING: running this test many times across many
strategy pairs and cherry-picking the "significant" ones is a real, easy
way to fabricate significance that isn't there (data snooping). Anyone
using this module to compare more than one pair of strategies should widen
their significance threshold accordingly (e.g. Bonferroni: divide alpha by
the number of comparisons actually made) — this module does not do that
adjustment automatically, since it has no way to know how many comparisons
a caller has made across separate calls.
"""

import numpy as np
import pandas as pd

from risk.metrics import sharpe_ratio

EULER_MASCHERONI = 0.5772156649015329  # γ, appears in the expected-max-of-N-Gumbel-like-variables formula below

DEFAULT_N_BOOTSTRAP = 2000
DEFAULT_BLOCK_SIZE = 20
DEFAULT_CONFIDENCE = 0.95


def _block_bootstrap_indices(n: int, block_size: int, rng: np.random.RandomState) -> np.ndarray:
    """One circular block-bootstrap resample of indices into a length-n series.
    Circular: a block starting near the end wraps around to the beginning,
    rather than being truncated short — keeps every resample exactly length n."""
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.randint(0, n, size=n_blocks)
    indices = np.concatenate([np.arange(s, s + block_size) % n for s in starts])
    return indices[:n]


def bootstrap_sharpe_ci(
    returns: pd.Series,
    risk_free_rate_annual: float = 0.0,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    block_size: int = DEFAULT_BLOCK_SIZE,
    confidence: float = DEFAULT_CONFIDENCE,
    random_state: int | None = None,
) -> dict:
    """
    `block_size` should be small enough that you have many non-overlapping
    blocks in your sample (rule of thumb: block_size ~ n^(1/3) for large n,
    but for a small backtest — a few hundred to a couple thousand days —
    20 (roughly a trading month) is a reasonable, commonly-used default
    rather than something to tune per-run.
    """
    if len(returns) < block_size * 2:
        raise ValueError(
            f"Only {len(returns)} return observations, need at least {block_size * 2} "
            f"(2x block_size={block_size}) for a meaningful block bootstrap. "
            f"Lower block_size or provide a longer backtest."
        )

    point_estimate = sharpe_ratio(returns, risk_free_rate_annual)
    if point_estimate is None:
        raise ValueError("Cannot bootstrap Sharpe: point-estimate volatility is ~0 (undefined Sharpe)")

    rng = np.random.RandomState(random_state)
    values = returns.to_numpy()
    n = len(values)
    bootstrap_sharpes = []
    for _ in range(n_bootstrap):
        idx = _block_bootstrap_indices(n, block_size, rng)
        resampled = pd.Series(values[idx])
        s = sharpe_ratio(resampled, risk_free_rate_annual)
        if s is not None:
            bootstrap_sharpes.append(s)

    if len(bootstrap_sharpes) < n_bootstrap * 0.5:
        raise ValueError(
            f"Only {len(bootstrap_sharpes)}/{n_bootstrap} bootstrap replicates produced a defined "
            f"Sharpe (rest had ~zero-volatility resamples) — results would be unreliable."
        )

    alpha = 1 - confidence
    ci_low, ci_high = np.percentile(bootstrap_sharpes, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return {
        "point_estimate": point_estimate,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "confidence": confidence,
        "n_bootstrap": len(bootstrap_sharpes),
        "block_size": block_size,
        "excludes_zero": bool(ci_low > 0 or ci_high < 0),
    }


def bootstrap_cagr_ci(
    returns: pd.Series,
    periods_per_year: int = 252,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    block_size: int = DEFAULT_BLOCK_SIZE,
    confidence: float = DEFAULT_CONFIDENCE,
    random_state: int | None = None,
) -> dict:
    """Same block-bootstrap machinery, applied to CAGR instead of Sharpe.
    NOTE: block-resampling returns and then compounding them does NOT
    preserve the original path's serial ORDER — this estimates uncertainty
    in the ANNUALIZED RATE implied by the return distribution, not "what
    would have happened on a resorted timeline" (that distinction matters:
    it's a statement about the estimator's sampling uncertainty, not a
    claim about alternate histories)."""
    if len(returns) < block_size * 2:
        raise ValueError(
            f"Only {len(returns)} return observations, need at least {block_size * 2} "
            f"(2x block_size={block_size})."
        )

    def _cagr(rets: np.ndarray) -> float:
        total = np.prod(1 + rets)
        years = len(rets) / periods_per_year
        return float(total ** (1 / years) - 1) if years > 0 else float("nan")

    point_estimate = _cagr(returns.to_numpy())

    rng = np.random.RandomState(random_state)
    values = returns.to_numpy()
    n = len(values)
    bootstrap_cagrs = []
    for _ in range(n_bootstrap):
        idx = _block_bootstrap_indices(n, block_size, rng)
        bootstrap_cagrs.append(_cagr(values[idx]))

    alpha = 1 - confidence
    ci_low, ci_high = np.percentile(bootstrap_cagrs, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return {
        "point_estimate": point_estimate,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "confidence": confidence,
        "n_bootstrap": n_bootstrap,
        "block_size": block_size,
        "excludes_zero": bool(ci_low > 0 or ci_high < 0),
    }


def paired_bootstrap_comparison(
    returns_a: pd.Series,
    returns_b: pd.Series,
    metric: str = "sharpe",
    risk_free_rate_annual: float = 0.0,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    block_size: int = DEFAULT_BLOCK_SIZE,
    confidence: float = DEFAULT_CONFIDENCE,
    random_state: int | None = None,
) -> dict:
    """Is strategy A's metric meaningfully different from strategy B's,
    given they were tested on the SAME underlying market days (correlated,
    not independent, samples)? Resamples the SAME block start-indices for
    both series in each replicate — preserves the shared-market pairing —
    then looks at the distribution of (metric_a - metric_b) across replicates.

    `metric`: "sharpe" or "cagr".

    Returns `prob_a_better`: the fraction of bootstrap replicates where A's
    metric exceeded B's — a more intuitive framing than only a CI ("there's
    a 73% chance A is genuinely better, given this data" vs. a bare
    interval), reported alongside the CI on the difference, not instead of it.
    """
    if metric not in ("sharpe", "cagr"):
        raise ValueError(f"metric must be 'sharpe' or 'cagr', got '{metric}'")
    if len(returns_a) != len(returns_b):
        raise ValueError(
            f"returns_a ({len(returns_a)}) and returns_b ({len(returns_b)}) must be the same length "
            f"— they should be the SAME dates for a paired comparison to be meaningful."
        )
    n = len(returns_a)
    if n < block_size * 2:
        raise ValueError(f"Only {n} observations, need at least {block_size * 2} (2x block_size={block_size}).")

    def _metric(rets: np.ndarray) -> float | None:
        if metric == "sharpe":
            return sharpe_ratio(pd.Series(rets), risk_free_rate_annual)
        total = np.prod(1 + rets)
        years = len(rets) / 252
        return float(total ** (1 / years) - 1) if years > 0 else None

    values_a = returns_a.to_numpy()
    values_b = returns_b.to_numpy()
    point_a = _metric(values_a)
    point_b = _metric(values_b)
    if point_a is None or point_b is None:
        raise ValueError("Cannot compare: one series has ~zero volatility (undefined Sharpe)")
    point_diff = point_a - point_b

    rng = np.random.RandomState(random_state)
    diffs = []
    n_a_better = 0
    n_valid = 0
    for _ in range(n_bootstrap):
        idx = _block_bootstrap_indices(n, block_size, rng)  # SAME indices for both — paired
        m_a = _metric(values_a[idx])
        m_b = _metric(values_b[idx])
        if m_a is None or m_b is None:
            continue
        diffs.append(m_a - m_b)
        if m_a > m_b:
            n_a_better += 1
        n_valid += 1

    if n_valid < n_bootstrap * 0.5:
        raise ValueError(f"Only {n_valid}/{n_bootstrap} valid replicates — results would be unreliable.")

    alpha = 1 - confidence
    ci_low, ci_high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return {
        "metric": metric,
        "point_a": point_a,
        "point_b": point_b,
        "point_diff": point_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "confidence": confidence,
        "prob_a_better": n_a_better / n_valid,
        "n_bootstrap": n_valid,
        "block_size": block_size,
        "significant": bool(ci_low > 0 or ci_high < 0),
    }


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = 252,
    sharpe_std_across_trials: float | None = None,
) -> dict:
    """
    Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio: Correcting
    for Selection Bias, Backtest Overfitting and Non-Normality."

    Answers a DIFFERENT question than bootstrap_sharpe_ci above: given that
    `n_trials` strategies/configurations were tried and THIS ONE was
    selected (e.g. because it had the best observed Sharpe), what's the
    probability its TRUE Sharpe is actually positive/skillful — once you
    account for (a) the fact that trying N things and picking the best
    produces an impressively high MAXIMUM purely by chance even if none of
    them have any real edge, and (b) non-normal (skewed, fat-tailed)
    returns making the naive Sharpe estimator's apparent precision an
    overstatement of the truth.

    This is DIRECTLY relevant to tonight's own portfolio work: 4 strategies
    were tested across 2 time windows earlier this session — that's
    multiple comparisons, and picking whichever looked best without this
    correction is exactly the kind of "data snooping" this project's own
    audit flagged as a real risk (see phases.md's Section 9 note on
    statistical significance testing).

    Returns `deflated_sharpe_ratio`: a probability in [0, 1] — NOT a
    p-value in the usual "reject the null" sense, but the probability the
    true Sharpe exceeds zero given the selection process. Conventionally,
    values above ~0.95 are treated as good evidence of genuine skill.

    `sharpe_std_across_trials`: ideally the actual standard deviation of
    the Sharpe ratios across all N trials that were run (if you have them).
    If not supplied, this function ASSUMES the N trials' Sharpes have
    roughly the same sampling variance as this one's own estimate — a
    common simplifying approximation when the full cross-trial distribution
    isn't available, stated explicitly here rather than silently assumed.
    """
    values = returns.to_numpy()
    n = len(values)
    if n < 10:
        raise ValueError(f"Need a reasonably-sized sample for skew/kurtosis estimates to be meaningful, got {n} observations")
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    period_rf = risk_free_rate_annual / periods_per_year
    excess = values - period_rf
    std_excess = excess.std(ddof=1)
    if std_excess < 1e-12:
        raise ValueError("Cannot compute: near-zero volatility in this return series")
    sr = float(excess.mean() / std_excess)  # PERIOD-frequency Sharpe — the DSR formula operates at whatever frequency `returns` is sampled at, not an annualized figure

    # scipy isn't imported at module level elsewhere in this file (only
    # numpy/pandas) — importing here keeps the dependency local to the one
    # function that needs it, matching this module's existing style.
    from scipy import stats

    skew = float(stats.skew(excess))
    kurtosis = float(stats.kurtosis(excess, fisher=False))  # RAW kurtosis (normal=3), matching the DSR formula's convention

    # Non-normality-adjusted sampling variance of the SR estimator (Mertens 2002 / Bailey & Lopez de Prado)
    var_sr = (1 - skew * sr + (kurtosis - 1) / 4 * sr**2) / (n - 1)
    if var_sr <= 0:
        raise ValueError(
            f"Computed a non-positive Sharpe sampling variance ({var_sr:.4g}) — this can happen with "
            f"extreme skew/kurtosis in a small sample. The DSR isn't reliable here; treat this as "
            f"'inconclusive with this sample,' not as strong evidence either way."
        )
    std_sr = float(np.sqrt(var_sr))

    if sharpe_std_across_trials is None:
        sharpe_std_across_trials = std_sr

    if n_trials == 1:
        expected_max_sr = 0.0  # no selection-among-many bias with a single trial
    else:
        z1 = stats.norm.ppf(1 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
        expected_max_sr = float(sharpe_std_across_trials * ((1 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2))

    dsr = float(stats.norm.cdf((sr - expected_max_sr) / std_sr))

    return {
        "sharpe_ratio_period": sr,
        "sharpe_ratio_annualized": sr * np.sqrt(periods_per_year),
        "n_trials": n_trials,
        "expected_max_sharpe_from_trials": expected_max_sr,
        "deflated_sharpe_ratio": dsr,
        "skew": skew,
        "kurtosis": kurtosis,
        "n_observations": n,
    }