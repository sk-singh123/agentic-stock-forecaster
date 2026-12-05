import numpy as np
import pandas as pd
import pytest

from graph import features


def test_build_feature_vector_preserves_schema_order():
    combined = {"roe": 0.2, "net_margin": 0.1, "unrelated_field": 999}
    vector = features.build_feature_vector(combined)
    assert len(vector) == len(features.NODE_FEATURE_NAMES)
    assert vector[features.NODE_FEATURE_NAMES.index("net_margin")] == 0.1
    assert vector[features.NODE_FEATURE_NAMES.index("roe")] == 0.2


def test_build_feature_vector_missing_fields_are_nan():
    vector = features.build_feature_vector({})
    assert all(np.isnan(v) for v in vector)


def test_build_feature_matrix_shape():
    symbol_features = {
        "AAPL": features.build_feature_vector({"net_margin": 0.3}),
        "MSFT": features.build_feature_vector({"net_margin": 0.35}),
    }
    df = features.build_feature_matrix(symbol_features)
    assert df.shape == (2, len(features.NODE_FEATURE_NAMES))
    assert list(df.columns) == features.NODE_FEATURE_NAMES


def test_standardize_features_produces_zero_mean_unit_variance_for_complete_column():
    df = pd.DataFrame({"net_margin": [0.1, 0.2, 0.3, 0.4]})
    result = features.standardize_features(df)
    assert result["net_margin"].mean() == pytest.approx(0.0, abs=1e-9)
    assert result["net_margin"].std() == pytest.approx(1.0, abs=1e-9)


def test_standardize_features_imputes_missing_as_zero():
    df = pd.DataFrame({"net_margin": [0.1, 0.2, np.nan, 0.4]})
    result = features.standardize_features(df)
    assert result["net_margin"].iloc[2] == 0.0  # imputed to the post-standardization "average"


def test_standardize_features_handles_constant_column_without_division_error():
    df = pd.DataFrame({"net_margin": [0.2, 0.2, 0.2]})
    result = features.standardize_features(df)
    assert not result["net_margin"].isna().any()  # no NaN/inf from a zero-std division
    assert np.isfinite(result["net_margin"]).all()
