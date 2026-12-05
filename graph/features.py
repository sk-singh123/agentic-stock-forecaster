"""
Node feature construction for the stock graph.

Every node needs a feature vector of the SAME fixed length and order, so
NODE_FEATURE_NAMES is a hardcoded schema (a subset of Phase 6's financial
metrics + Phase 7's technical indicators) — adding feature #11 means
updating this one list, nothing else.
"""

import pandas as pd

NODE_FEATURE_NAMES: list[str] = [
    "net_margin",
    "roe",
    "roa",
    "debt_to_equity",
    "current_ratio",
    "fcf_margin",
    "gross_margin",
    "rsi_14",
    "macd_histogram",
    "atr_14",
]


def build_feature_vector(combined: dict[str, float]) -> list[float]:
    """combined = latest metrics + indicators merged for one symbol. Missing -> NaN (not 0 yet —
    standardize_features() decides how to impute, keeping this function a pure, honest passthrough)."""
    return [combined.get(name, float("nan")) for name in NODE_FEATURE_NAMES]


def build_feature_matrix(symbol_features: dict[str, list[float]]) -> pd.DataFrame:
    """symbol_features: {symbol: feature_vector}. Returns a DataFrame, rows=symbols, columns=NODE_FEATURE_NAMES."""
    return pd.DataFrame.from_dict(symbol_features, orient="index", columns=NODE_FEATURE_NAMES)


def standardize_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Z-score each column across the given cohort of symbols (cross-sectional,
    same philosophy as Phase 8's percentile scoring — "relative to these
    peers," not some fixed external scale). Missing values are imputed as 0
    AFTER standardization, meaning "average for this cohort" — a real
    limitation (mean imputation can understate true variance) but a
    reasonable default for a first pass.
    """
    mean = df.mean(axis=0, skipna=True)
    std = df.std(axis=0, skipna=True).replace(0, 1)  # avoid div-by-zero for a constant column
    standardized = (df - mean) / std
    return standardized.fillna(0.0)