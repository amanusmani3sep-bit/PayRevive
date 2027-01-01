"""Automated tests for PayRevive v0.4 dataset, error realism, leakage, and model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.src.features import BANNED_FOR_T0, assert_no_leakage
from ml.src.schema_v04 import COLUMNS_V04, DISALLOWED_ERROR_REASONS_BY_METHOD, T0_FEATURES_V04
from ml.src.train_failure_v04 import select_t0_xy_v04


def test_v04_schema_and_no_leakage() -> None:
    assert len(COLUMNS_V04) == 40
    assert_no_leakage(T0_FEATURES_V04)
    assert not (set(T0_FEATURES_V04) & BANNED_FOR_T0)
    for col in ("day_of_month", "is_month_end", "days_until_month_end"):
        assert col in T0_FEATURES_V04


def test_v04_rail_compatible_errors_and_non_deterministic_reasons() -> None:
    df = pd.read_parquet(Path("ml/data/v04/payments_full.parquet"))
    failed = df[df["payment_failed"] == 1]

    for method, disallowed in DISALLOWED_ERROR_REASONS_BY_METHOD.items():
        sub = failed[failed["payment_method"] == method]
        assert sub["error_reason"].isin(disallowed).sum() == 0

    reason_cats = failed.groupby("error_reason", observed=True)["failure_category"].nunique()
    assert (reason_cats > 1).sum() >= 3


def test_v04_retry_lifecycle_and_burn_in() -> None:
    df = pd.read_parquet(Path("ml/data/v04/payments_full.parquet"))
    # Warm-up burn-in ensures cold-start is well below 10%
    assert (df["customer_past_attempts_30d"] == 0).mean() < 0.08

    ret = df.sort_values(["order_id", "attempt_number"]).copy()
    ret["prev_ts"] = ret.groupby("order_id", observed=True)["attempted_at"].shift(1)
    ret["prev_cat"] = ret.groupby("order_id", observed=True)["failure_category"].shift(1)
    r = ret[ret["attempt_number"] >= 2]
    gaps = (r["attempted_at"] - r["prev_ts"]).dt.total_seconds()
    # Any NaN gap must be a Day-1 retry whose attempt 1 occurred in the discarded warm-up window
    obs_start = df["attempted_at"].min()
    orphan = r[r["prev_ts"].isna()]
    assert (orphan["attempted_at"] - obs_start < pd.Timedelta(hours=48)).all()
    assert (gaps.dropna() >= 60).all()
    assert (r["prev_cat"] == "invalid_instrument").sum() == 0
    assert (r["prev_cat"] == "risk_or_fraud_block").sum() == 0


def test_v04_model_loads_and_preserves_v03() -> None:
    assert Path("ml/models/failure_prediction_pipeline.joblib").exists()
    v04_path = Path("ml/models/v04/failure_prediction_pipeline.joblib")
    assert v04_path.exists()
    pipe = joblib.load(v04_path)
    test_df = pd.read_parquet(Path("ml/data/v04/test.parquet")).head(50)
    X_test, _ = select_t0_xy_v04(test_df)
    probs = pipe.predict_proba(X_test)[:, 1]
    assert probs.shape == (50,)
    assert np.isfinite(probs).all()
    assert ((probs >= 0.0) & (probs <= 1.0)).all()

    meta = json.loads(Path("ml/models/v04/failure_prediction_metadata.json").read_text(encoding="utf-8"))
    assert meta["dataset_version"] == "v0.4"
    assert meta["feature_count"] == len(T0_FEATURES_V04)
