"""Train & evaluate T0 Payment Failure Prediction pipeline on v0.4 dataset.

Saves artifacts strictly under ml/models/v04/ and ml/reports/v04/ so v0.3 baseline is untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .features import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    ENGINEERED_FLAG_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    T0FeatureEngineer,
    assert_no_leakage,
)
from .schema_v04 import NEW_CALENDAR_FEATURES, T0_FEATURES_V04
from .train_failure import build_threshold_table, compute_metrics

SEED = 42

# Reference v0.3 baseline (DIFFERENT dataset — non-identical benchmark!)
V03_REFERENCE = {
    "model_version": "lr-v0.3.0",
    "note": "Evaluated on v0.3 90-day dataset (no burn-in, no month-end feature). Non-identical benchmark.",
    "test_pr_auc": 0.3543,
    "test_roc_auc": 0.7517,
    "test_brier_score": 0.2054,
    "test_precision": 0.3493,
    "test_recall": 0.4217,
    "test_f1": 0.3821,
}


def select_t0_xy_v04(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    assert_no_leakage(T0_FEATURES_V04)
    X = df[T0_FEATURES_V04].copy()
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("object").where(X[col].notna(), other=np.nan)
    for col in NUMERIC_FEATURES + ["day_of_month", "days_until_month_end"]:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    for col in BOOLEAN_FEATURES + ["is_month_end"]:
        X[col] = X[col].astype("bool")
    return X, df[TARGET_COL].astype(int).to_numpy()


def build_preprocessor_v04(scale_numeric: bool = False) -> Pipeline:
    num_cols = (
        NUMERIC_FEATURES
        + ["day_of_month", "days_until_month_end"]
        + ENGINEERED_NUMERIC_FEATURES
    )
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    flag_cols = BOOLEAN_FEATURES + ["is_month_end"] + ENGINEERED_FLAG_FEATURES
    transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
            ("flag", SimpleImputer(strategy="most_frequent"), flag_cols),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("engineer", T0FeatureEngineer()), ("columns", transformer)])


def main() -> None:
    data_dir = Path("ml/data/v04")
    models_dir = Path("ml/models/v04")
    reports_dir = Path("ml/reports/v04")
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    X_train, y_train = select_t0_xy_v04(train_df)
    X_val, y_val = select_t0_xy_v04(val_df)
    X_test, y_test = select_t0_xy_v04(test_df)

    print(
        f"v0.4 splits — train: {len(X_train):,} ({y_train.mean()*100:.2f}%), "
        f"val: {len(X_val):,} ({y_val.mean()*100:.2f}%), "
        f"test: {len(X_test):,} ({y_test.mean()*100:.2f}%)"
    )

    candidates: list[tuple[str, str, Pipeline, dict[str, Any], dict[str, dict[str, float]]]] = []
    pos_ratio = round((len(y_train) - int(y_train.sum())) / max(int(y_train.sum()), 1), 2)

    # 1. Logistic Regression
    best_lr = None
    for alpha_val in [1.0, 10.0, 30.0]:
        for cw in [None, "balanced"]:
            pipe = Pipeline([
                ("prep", build_preprocessor_v04(scale_numeric=True)),
                ("model", LogisticRegression(alpha=alpha_val, max_iter=1500, class_weight=cw, random_state=SEED)),
            ])
            pipe.fit(X_train, y_train)
            tt = build_threshold_table(y_val, pipe.predict_proba(X_val)[:, 1])
            item = ("logistic_regression", "lr-v0.4.0", pipe, {"alpha": alpha_val, "class_weight": cw}, tt)
            if best_lr is None or tt["best_f1"]["pr_auc"] > best_lr[4]["best_f1"]["pr_auc"]:
                best_lr = item
    candidates.append(best_lr)

    # 2. Random Forest
    pipe_rf = Pipeline([
        ("prep", build_preprocessor_v04(scale_numeric=False)),
        ("model", RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=6, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)),
    ])
    pipe_rf.fit(X_train, y_train)
    candidates.append((
        "random_forest", "rf-v0.4.0", pipe_rf,
        {"n_estimators": 300, "max_depth": 14, "min_samples_leaf": 6},
        build_threshold_table(y_val, pipe_rf.predict_proba(X_val)[:, 1]),
    ))

    # 3. HistGradientBoosting
    pipe_hgb = Pipeline([
        ("prep", build_preprocessor_v04(scale_numeric=False)),
        ("model", HistGradientBoostingClassifier(max_iter=350, max_depth=4, learning_rate=0.04, min_samples_leaf=40, l2_regularization=2.0, random_state=SEED)),
    ])
    pipe_hgb.fit(X_train, y_train)
    candidates.append((
        "hist_gradient_boosting", "hgb-v0.4.0", pipe_hgb,
        {"max_iter": 350, "max_depth": 4, "learning_rate": 0.04},
        build_threshold_table(y_val, pipe_hgb.predict_proba(X_val)[:, 1]),
    ))

    # 4. XGBoost
    best_xgb = None
    for depth, lr, spw in [(3, 0.04, 1.0), (4, 0.03, 1.0), (3, 0.04, pos_ratio)]:
        pipe = Pipeline([
            ("prep", build_preprocessor_v04(scale_numeric=False)),
            ("model", XGBClassifier(
                n_estimators=400, max_depth=depth, learning_rate=lr,
                min_child_weight=10, reg_lambda=3.0, subsample=0.85, colsample_bytree=0.80,
                scale_pos_weight=spw, eval_metric="aucpr", random_state=SEED, n_jobs=-1,
            )),
        ])
        pipe.fit(X_train, y_train)
        tt = build_threshold_table(y_val, pipe.predict_proba(X_val)[:, 1])
        item = ("xgboost", "xgb-v0.4.0", pipe, {"max_depth": depth, "learning_rate": lr, "scale_pos_weight": spw}, tt)
        if best_xgb is None or tt["best_f1"]["pr_auc"] > best_xgb[4]["best_f1"]["pr_auc"]:
            best_xgb = item
    candidates.append(best_xgb)

    print("\n=== v0.4 Validation Model Comparison ===")
    for name, ver, _, params, tt in candidates:
        m = tt["best_f1"]
        print(f"  {name:24s} | PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | Brier={m['brier_score']:.4f} | F1={m['f1']:.4f} (P={m['precision']:.3f}, R={m['recall']:.3f}, thr={m['threshold']:.3f})")

    best_name, best_ver, best_pipe, best_params, best_tt = max(
        candidates, key=lambda c: c[4]["best_f1"]["pr_auc"]
    )
    thr = best_tt["best_f1"]["threshold"]
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_prob, threshold=thr)
    test_high_rec = compute_metrics(y_test, test_prob, threshold=best_tt["high_recall_65"]["threshold"])
    cm = confusion_matrix(y_test, (test_prob >= thr).astype(int)).tolist()
    cls_rep = classification_report(y_test, (test_prob >= thr).astype(int), target_names=["captured", "failed"], digits=4)

    print(f"\nSelected v0.4 model (best val PR-AUC): {best_name} ({best_ver})")
    print("=== v0.4 Final Untouched Test Metrics ===")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")
    print(f"High-recall test (val thr={test_high_rec['threshold']:.3f}): P={test_high_rec['precision']:.4f}, R={test_high_rec['recall']:.4f}, F1={test_high_rec['f1']:.4f}")

    joblib.dump(best_pipe, models_dir / "failure_prediction_pipeline.joblib")
    meta = {
        "model_name": best_name,
        "model_version": best_ver,
        "dataset_version": "v0.4",
        "feature_count": len(T0_FEATURES_V04),
        "new_calendar_features": NEW_CALENDAR_FEATURES,
        "selected_threshold": round(thr, 6),
        "best_params": best_params,
        "v03_non_identical_reference": V03_REFERENCE,
        "validation_comparison": {
            n: {"params": p, "metrics": tt["best_f1"], "threshold_analysis": tt}
            for n, _, _, p, tt in candidates
        },
        "test_failure_rate": float(y_test.mean()),
        "test_metrics": test_metrics,
        "test_high_recall_metrics": test_high_rec,
        "test_confusion_matrix": cm,
        "test_classification_report": cls_rep,
    }
    (models_dir / "failure_prediction_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
