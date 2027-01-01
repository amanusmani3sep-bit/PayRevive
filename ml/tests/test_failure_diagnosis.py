"""Automated tests for PayRevive T1 Failure Diagnosis pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.src.failure_diagnosis import (
    BANNED_FOR_T1,
    CLASS_NAMES,
    T1_FEATURES,
    assert_no_t1_leakage,
    build_t1_preprocessor,
    predict_diagnosis,
    select_t1_xy,
)


def test_t1_features_contain_no_banned_columns() -> None:
    assert_no_t1_leakage(T1_FEATURES)
    assert not (set(T1_FEATURES) & BANNED_FOR_T1)


@pytest.mark.parametrize(
    "bad_col",
    [
        "payment_id",
        "order_id",
        "customer_id",
        "attempted_at",
        "gateway_status",
        "payment_failed",
        "failure_category",
        "recovery_strategy",
        "recovered",
        "recovered_amount_inr",
        "time_to_recovery_sec",
    ],
)
def test_t1_leakage_guard_rejects_banned(bad_col: str) -> None:
    with pytest.raises(ValueError, match="leakage"):
        assert_no_t1_leakage(T1_FEATURES + [bad_col])


def test_t1_preprocessing_and_all_8_categories() -> None:
    train_df = pd.read_parquet(Path("ml/data/v04/train.parquet"))
    X, y = select_t1_xy(train_df)
    assert set(np.unique(y)) == set(range(len(CLASS_NAMES)))
    assert len(CLASS_NAMES) == 8

    prep = build_t1_preprocessor(scale_numeric=True)
    Xt = prep.fit_transform(X.head(300))
    assert Xt.shape[0] == 300
    assert np.isfinite(Xt).all()


def test_t1_saved_model_inference_and_reproducibility() -> None:
    model_path = Path("ml/models/v04/failure_diagnosis_pipeline.joblib")
    assert model_path.exists()
    pipe = joblib.load(model_path)

    test_df = pd.read_parquet(Path("ml/data/v04/test.parquet"))
    failed_sample = test_df[test_df["payment_failed"] == 1].head(25)

    out1 = predict_diagnosis(pipe, failed_sample)
    out2 = predict_diagnosis(pipe, failed_sample)
    assert len(out1) == 25
    assert out1 == out2
    for row in out1:
        assert row["failure_category"] in CLASS_NAMES
        assert 0.0 <= row["confidence"] <= 1.0
        assert set(row["probabilities"].keys()) == set(CLASS_NAMES)
        assert abs(sum(row["probabilities"].values()) - 1.0) < 0.02

    meta = json.loads(Path("ml/reports/t1/failure_diagnosis_metadata.json").read_text(encoding="utf-8"))
    assert meta["dataset_version"] == "v0.4"
    assert len(meta["class_names"]) == 8
