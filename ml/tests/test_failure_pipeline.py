"""Automated tests for T0 leakage prevention, preprocessing, and model inference."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.src.features import (
    BANNED_FOR_T0,
    assert_no_leakage,
    build_preprocessor,
    risk_band_from_prob,
    select_t0_xy,
)
from ml.src.schema import T0_FEATURES


def test_t0_features_contain_no_banned_columns() -> None:
    assert_no_leakage(T0_FEATURES)
    assert not (set(T0_FEATURES) & BANNED_FOR_T0)


@pytest.mark.parametrize(
    "bad_col",
    [
        "payment_id",
        "order_id",
        "customer_id",
        "attempted_at",
        "gateway_status",
        "payment_failed",
        "error_code",
        "error_source",
        "error_step",
        "error_reason",
        "error_description",
        "gateway_latency_ms",
        "failure_category",
        "recovery_strategy",
        "action_cost_inr",
        "recovered",
        "recovered_amount_inr",
        "time_to_recovery_sec",
    ],
)
def test_assert_no_leakage_rejects_banned_column(bad_col: str) -> None:
    with pytest.raises(ValueError, match="leakage"):
        assert_no_leakage(T0_FEATURES + [bad_col])


def test_preprocessor_handles_missing_and_unseen_categories() -> None:
    train_df = pd.read_parquet(Path("ml/data/train.parquet")).head(500)
    X_train, y_train = select_t0_xy(train_df)
    assert set(np.unique(y_train)).issubset({0, 1})

    prep = build_preprocessor(scale_numeric=True)
    prep.fit(X_train)

    # Craft a row with unseen categories and missing values
    sample = X_train.iloc[[0]].copy()
    sample.loc[:, "issuer_bank"] = "UNKNOWN_NEW_BANK"
    sample.loc[:, "device_type"] = np.nan
    sample.loc[:, "customer_past_fail_rate_30d"] = np.nan

    transformed = prep.transform(sample)
    assert transformed.shape[0] == 1
    assert np.isfinite(transformed).all()


def test_saved_model_loads_and_predicts_valid_probabilities() -> None:
    model_path = Path("ml/models/failure_prediction_pipeline.joblib")
    assert model_path.exists(), "Train the pipeline first so model artifact exists."

    pipeline = joblib.load(model_path)
    test_df = pd.read_parquet(Path("ml/data/test.parquet")).head(50)
    X_test, _ = select_t0_xy(test_df)

    probs = pipeline.predict_proba(X_test)[:, 1]
    assert probs.shape == (50,)
    assert np.isfinite(probs).all()
    assert ((probs >= 0.0) & (probs <= 1.0)).all()
    assert all(risk_band_from_prob(float(p)) in {"low", "medium", "high"} for p in probs)


def test_saved_metadata_uses_t0_only_and_has_required_fields() -> None:
    import json

    meta_path = Path("ml/models/failure_prediction_metadata.json")
    assert meta_path.exists(), "Train the pipeline first so metadata exists."
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["feature_count"] == len(T0_FEATURES)
    assert meta["target"] == "payment_failed"
    assert "synthetic" in meta["data_note"].lower()
    assert 0.0 < meta["selected_threshold"] < 1.0
    assert "test_metrics" in meta and "pr_auc" in meta["test_metrics"]
    assert "validation_comparison" in meta
