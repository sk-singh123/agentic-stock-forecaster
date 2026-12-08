"""Backtests for VaR series and for breach-probability forecasts. Pure functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from forecasting.backtesting import kupiec_test

__all__ = ["kupiec_test", "christoffersen_test", "var_backtest", "classifier_report", "reliability_table",
           "expected_calibration_error", "confusion_at", "bootstrap_difference"]


def _loglik(n_miss: int, n_hit: int, p: float) -> float:
    return (n_miss * np.log(1 - p) if n_miss else 0.0) + (n_hit * np.log(p) if n_hit else 0.0)


def christoffersen_test(breaches, expected_rate: float) -> dict:
    """Independence (is a breach more likely the day after a breach?) and conditional coverage (that plus the right rate).

    With no breach followed by another day, independence can't be tested and its p-value is None.
    """
    b = np.asarray(breaches, dtype=int)
    if len(b) < 2:
        raise ValueError("need at least 2 days")
    before, after = b[:-1], b[1:]
    n = {(i, j): int(np.sum((before == i) & (after == j))) for i in (0, 1) for j in (0, 1)}
    quiet, hit = n[0, 0] + n[0, 1], n[1, 0] + n[1, 1]
    kupiec = kupiec_test(int(b.sum()), len(b), expected_rate)
    if quiet == 0 or hit == 0:
        return {"independence_p": None, "conditional_coverage_p": None, "breach_after_breach": n[1, 1], **kupiec}
    p01, p11, p = n[0, 1] / quiet, n[1, 1] / hit, (n[0, 1] + n[1, 1]) / (quiet + hit)
    independent = _loglik(n[0, 0] + n[1, 0], n[0, 1] + n[1, 1], p)
    dependent = _loglik(n[0, 0], n[0, 1], p01) + _loglik(n[1, 0], n[1, 1], p11)
    lr = max(0.0, 2 * (dependent - independent))
    return {"independence_p": float(stats.chi2.sf(lr, 1)),
            "conditional_coverage_p": float(stats.chi2.sf(lr + kupiec["lr"], 2)),
            "breach_after_breach": n[1, 1], **kupiec}


def var_backtest(returns: pd.Series, var: pd.Series, alpha: float, es: pd.Series | None = None) -> dict:
    """Coverage, clustering and size of the losses beyond a VaR series. All losses are positive fractions."""
    frame = pd.DataFrame({"r": returns, "var": var, "es": es if es is not None else np.nan}).dropna(subset=["r", "var"])
    breach = frame["r"] < -frame["var"]
    test = christoffersen_test(breach, alpha)
    over = (-frame["r"] - frame["var"])[breach]
    out = {"observations": len(frame), "breaches": int(breach.sum()), "expected_breaches": alpha * len(frame),
           "breach_rate": test["rate"], "nominal": alpha, "kupiec_p": test["p_value"],
           "independence_p": test["independence_p"], "conditional_coverage_p": test["conditional_coverage_p"],
           "mean_exceedance": float(over.mean()) if len(over) else None,
           "max_exceedance": float(over.max()) if len(over) else None, "mean_var": float(frame["var"].mean())}
    if es is not None and breach.any():
        shortfall = float(-frame["r"][breach].mean())
        predicted = float(frame["es"][breach].mean())
        out.update(shortfall_on_breach=shortfall, predicted_es_on_breach=predicted, es_error=shortfall - predicted)
    return out


def reliability_table(y, p, bins: int = 5) -> pd.DataFrame:
    """Predicted against observed breach rate, in equal-count groups of predicted probability."""
    frame = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)})
    # Rank first: isotonic probabilities have many ties, which would merge bins.
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), min(bins, len(frame)), labels=False)
    out = frame.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), days=("y", "size"), breaches=("y", "sum"))
    return out.reset_index(drop=True)


def expected_calibration_error(y, p, bins: int = 5) -> float:
    table = reliability_table(y, p, bins)
    return float((table["days"] * (table["predicted"] - table["observed"]).abs()).sum() / table["days"].sum())


def confusion_at(y, p, threshold: float) -> dict:
    y, flagged = np.asarray(y, dtype=bool), np.asarray(p) > threshold
    tp, fp = int(np.sum(flagged & y)), int(np.sum(flagged & ~y))
    fn, tn = int(np.sum(~flagged & y)), int(np.sum(~flagged & ~y))
    return {"threshold": threshold, "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
            "hit_ratio": tp / (tp + fn) if tp + fn else None, "precision": tp / (tp + fp) if tp + fp else None}


def classifier_report(y, p, threshold: float, returns=None, recall_target: float = 0.5) -> dict:
    """Ranking, calibration and flag quality. Accuracy is left out: never flagging anything would score 97%."""
    from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    positives = int(y.sum())
    out = {"days": len(y), "breaches": positives, "base_rate": float(y.mean()), "brier": float(brier_score_loss(y, p)),
           "calibration_error": expected_calibration_error(y, p), "confusion": confusion_at(y, p, threshold)}
    if 0 < positives < len(y):
        precision, recall, _ = precision_recall_curve(y, p)
        out.update(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
                   precision_at_recall=float(precision[recall >= recall_target].max()), recall_target=recall_target)
    else:
        out.update(roc_auc=None, pr_auc=None, precision_at_recall=None, recall_target=recall_target)
    if returns is not None:
        r, flagged = np.asarray(returns, dtype=float), p > threshold
        for name, mask in (("flagged", flagged), ("unflagged", ~flagged)):
            out[f"mean_return_{name}"] = float(r[mask].mean()) if mask.any() else None
            out[f"worst_return_{name}"] = float(r[mask].min()) if mask.any() else None
    return out


def bootstrap_difference(y, p_a, p_b, metric: str, n_boot: int = 2000, block: int = 20, seed: int = 0) -> dict:
    """metric(a) - metric(b) with a 95% block-bootstrap interval. metric: 'roc_auc', 'pr_auc' or 'brier'."""
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    from portfolio.significance import _block_bootstrap_indices
    fn = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score, "brier": brier_score_loss}[metric]
    y, p_a, p_b = np.asarray(y, dtype=int), np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)
    rng = np.random.RandomState(seed)
    draws = []
    for _ in range(n_boot):
        i = _block_bootstrap_indices(len(y), block, rng)
        if 0 < y[i].sum() < len(i):
            draws.append(fn(y[i], p_a[i]) - fn(y[i], p_b[i]))
    draws = np.asarray(draws)
    low, high = np.quantile(draws, [0.025, 0.975])
    p_value = min(1.0, 2 * max(1 / len(draws), min(np.mean(draws <= 0), np.mean(draws >= 0))))
    return {"metric": metric, "difference": float(fn(y, p_a) - fn(y, p_b)), "ci95": [float(low), float(high)], "p_value": float(p_value)}
