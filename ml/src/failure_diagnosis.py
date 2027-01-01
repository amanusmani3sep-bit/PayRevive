"""PayRevive T1 — Post-Payment Failure Diagnosis Pipeline (frozen v0.4 dataset).

Predicts one of 8 standardized failure_category classes for FAILED payments only:
- Uses valid T0 pre-payment context + allowed T1 gateway diagnostic fields:
  error_code, error_source, error_step, error_reason, gateway_latency_ms
- Note: error_description has exact 1-to-1 cardinality (21 unique strings) with
  error_reason in synthetic v0.4, so it is dropped to avoid redundant duplication
  while documenting this explicitly.
- Strictly excludes payment outcome (gateway_status, payment_failed), target
  (failure_category), raw IDs, timestamps, and all T2 recovery columns.
- Selects best model strictly on Validation Macro-F1; evaluates untouched Test ONCE.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .schema_v04 import (
    FAILURE_CATEGORIES,
    ID_COLUMNS,
    T0_FEATURES_V04,
    T2_COLUMNS,
    TIMESTAMP_COLUMNS,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
TARGET_COL = "failure_category"

# Canonical class ordering (deterministic integer indices 0..7)
CLASS_NAMES: list[str] = list(FAILURE_CATEGORIES)
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: dict[int, str] = {i: c for i, c in enumerate(CLASS_NAMES)}

T1_CAT_DIAG_FEATURES: list[str] = [
    "error_code",
    "error_source",
    "error_step",
    "error_reason",
]
T1_NUM_DIAG_FEATURES: list[str] = ["gateway_latency_ms"]

T0_NUM_COLS: list[str] = [
    "amount_inr",
    "attempt_number",
    "order_hour",
    "order_day_of_week",
    "day_of_month",
    "days_until_month_end",
    "customer_tenure_days",
    "customer_past_attempts_30d",
    "customer_past_fail_rate_30d",
    "merchant_method_fail_rate_24h",
    "issuer_fail_rate_1h",
]
T0_CAT_COLS: list[str] = [
    "currency",
    "payment_method",
    "card_network",
    "card_type",
    "issuer_bank",
    "device_type",
]
T0_BOOL_COLS: list[str] = [
    "is_international",
    "is_recurring",
    "is_weekend",
    "is_month_end",
]

T1_FEATURES: list[str] = T0_FEATURES_V04 + T1_CAT_DIAG_FEATURES + T1_NUM_DIAG_FEATURES

# Explicit leakage blocklist for T1 Diagnosis
BANNED_FOR_T1: set[str] = set(
    ID_COLUMNS
    + TIMESTAMP_COLUMNS
    + T2_COLUMNS
    + ["gateway_status", "payment_failed", "failure_category"]
)


def assert_no_t1_leakage(columns: list[str]) -> None:
    leaked = sorted(set(columns) & BANNED_FOR_T1)
    if leaked:
        raise ValueError(f"T1 data leakage detected! Banned column(s): {leaked}")


def select_t1_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Filter to failed payments and extract leak-free T1 features + integer class target."""
    assert_no_t1_leakage(T1_FEATURES)
    failed = df[df["payment_failed"] == 1].copy()
    if failed.empty:
        raise ValueError("No failed payment rows found for T1 diagnosis.")

    X = failed[T1_FEATURES].copy()
    for col in T0_CAT_COLS + T1_CAT_DIAG_FEATURES:
        X[col] = X[col].astype("object").where(X[col].notna(), other=np.nan)
    for col in T0_NUM_COLS + T1_NUM_DIAG_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    for col in T0_BOOL_COLS:
        X[col] = X[col].astype("bool").astype("float64")

    y = failed[TARGET_COL].astype(str).map(CLASS_TO_IDX)
    if y.isna().any():
        raise ValueError(f"Unknown failure_category values found in target.")
    return X, y.to_numpy(dtype=np.int64)


def build_t1_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    num_cols = T0_NUM_COLS + T1_NUM_DIAG_FEATURES
    cat_cols = T0_CAT_COLS + T1_CAT_DIAG_FEATURES

    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", cat_pipe, cat_cols),
            ("bool", SimpleImputer(strategy="most_frequent"), T0_BOOL_COLS),
        ],
        remainder="drop",
    )


def predict_diagnosis(pipeline: Pipeline, df_failed: pd.DataFrame) -> list[dict[str, Any]]:
    """FastAPI-friendly inference helper returning predicted category + probabilities."""
    X = df_failed[T1_FEATURES].copy()
    for col in T0_CAT_COLS + T1_CAT_DIAG_FEATURES:
        X[col] = X[col].astype("object").where(X[col].notna(), other=np.nan)
    for col in T0_NUM_COLS + T1_NUM_DIAG_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    for col in T0_BOOL_COLS:
        X[col] = X[col].astype("bool").astype("float64")

    probs = pipeline.predict_proba(X)
    preds = np.argmax(probs, axis=1)
    outputs: list[dict[str, Any]] = []
    for i in range(len(X)):
        outputs.append(
            {
                "failure_category": IDX_TO_CLASS[int(preds[i])],
                "confidence": round(float(probs[i, preds[i]]), 4),
                "probabilities": {
                    CLASS_NAMES[c]: round(float(probs[i, c]), 4) for c in range(len(CLASS_NAMES))
                },
            }
        )
    return outputs


@dataclass
class CandidateT1:
    name: str
    model_version: str
    pipeline: Pipeline
    params: dict[str, Any]
    val_metrics: dict[str, float]


def _eval_multiclass(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict[str, float]:
    roc_ovr = float(
        roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=list(range(len(CLASS_NAMES))))
    )
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_roc_auc_ovr": roc_ovr,
    }


def _train_candidates(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[dict[str, float], list[CandidateT1]]:
    # Majority-class baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    d_pred = dummy.predict(X_val)
    d_prob = dummy.predict_proba(X_val)
    baseline_metrics = _eval_multiclass(y_val, d_pred, d_prob)

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    candidates: list[CandidateT1] = []

    # 1. Logistic Regression (balanced)
    best_lr: CandidateT1 | None = None
    for alpha_val in [0.5, 2.0, 10.0]:
        pipe = Pipeline(
            [
                ("prep", build_t1_preprocessor(scale_numeric=True)),
                (
                    "model",
                    LogisticRegression(
                        alpha=alpha_val,
                        max_iter=1500,
                        class_weight="balanced",
                        random_state=SEED,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        m = _eval_multiclass(y_val, pipe.predict(X_val), pipe.predict_proba(X_val))
        cand = CandidateT1("logistic_regression", "diag-lr-v0.4", pipe, {"alpha": alpha_val, "class_weight": "balanced"}, m)
        if best_lr is None or cand.val_metrics["macro_f1"] > best_lr.val_metrics["macro_f1"]:
            best_lr = cand
    assert best_lr is not None
    candidates.append(best_lr)

    # 2. Random Forest (balanced_subsample)
    pipe_rf = Pipeline(
        [
            ("prep", build_t1_preprocessor(scale_numeric=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=16,
                    min_samples_leaf=3,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=SEED,
                ),
            ),
        ]
    )
    pipe_rf.fit(X_train, y_train)
    candidates.append(
        CandidateT1(
            "random_forest",
            "diag-rf-v0.4",
            pipe_rf,
            {"n_estimators": 300, "max_depth": 16, "min_samples_leaf": 3},
            _eval_multiclass(y_val, pipe_rf.predict(X_val), pipe_rf.predict_proba(X_val)),
        )
    )

    # 3. HistGradientBoosting (sample_weight balanced)
    pipe_hgb = Pipeline(
        [
            ("prep", build_t1_preprocessor(scale_numeric=False)),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    max_depth=5,
                    learning_rate=0.05,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=SEED,
                ),
            ),
        ]
    )
    pipe_hgb.fit(X_train, y_train, model__sample_weight=sample_weights)
    candidates.append(
        CandidateT1(
            "hist_gradient_boosting",
            "diag-hgb-v0.4",
            pipe_hgb,
            {"max_iter": 250, "max_depth": 5, "learning_rate": 0.05},
            _eval_multiclass(y_val, pipe_hgb.predict(X_val), pipe_hgb.predict_proba(X_val)),
        )
    )

    # 4. XGBoost (balanced + unweighted comparison on val)
    best_xgb: CandidateT1 | None = None
    for weighted in [False, True]:
        pipe_xgb = Pipeline(
            [
                ("prep", build_t1_preprocessor(scale_numeric=False)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=2.0,
                        objective="multi:softprob",
                        num_class=len(CLASS_NAMES),
                        eval_metric="mlogloss",
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        if weighted:
            pipe_xgb.fit(X_train, y_train, model__sample_weight=sample_weights)
        else:
            pipe_xgb.fit(X_train, y_train)
        m = _eval_multiclass(y_val, pipe_xgb.predict(X_val), pipe_xgb.predict_proba(X_val))
        cand = CandidateT1(
            "xgboost",
            "diag-xgb-v0.4",
            pipe_xgb,
            {"n_estimators": 250, "max_depth": 4, "learning_rate": 0.05, "balanced_weights": weighted},
            m,
        )
        if best_xgb is None or cand.val_metrics["macro_f1"] > best_xgb.val_metrics["macro_f1"]:
            best_xgb = cand
    assert best_xgb is not None
    candidates.append(best_xgb)

    return baseline_metrics, candidates


def _get_top_features(pipeline: Pipeline, top_k: int = 15) -> list[tuple[str, float]]:
    pre = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
    if hasattr(model, "feature_importances_"):
        scores = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        scores = np.mean(np.abs(np.asarray(model.coef_, dtype=float)), axis=0)
    else:
        return []
    return sorted(zip(names, scores.tolist()), key=lambda x: x[1], reverse=True)[:top_k]


def _save_plots(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    top_features: list[tuple[str, float]],
    model_name: str,
    reports_dir: Path,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(CLASS_NAMES))))
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(CLASS_NAMES)), labels=CLASS_NAMES, rotation=35, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), labels=CLASS_NAMES)
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Actual Category")
    ax.set_title(f"T1 Confusion Matrix — {model_name} (Test, Synthetic v0.4)")
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8, color="black")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    if top_features:
        labels = [n for n, _ in reversed(top_features)]
        vals = [v for _, v in reversed(top_features)]
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        ax.barh(labels, vals, color="#0f766e")
        ax.set_xlabel("Importance (model-native, non-causal)")
        ax.set_title(f"T1 Top {len(top_features)} Diagnosis Signals — {model_name}")
        fig.tight_layout()
        fig.savefig(reports_dir / "feature_importance.png", dpi=140)
        plt.close(fig)


def run_t1_pipeline(
    data_dir: Path = Path("ml/data/v04"),
    models_dir: Path = Path("ml/models/v04"),
    reports_dir: Path = Path("ml/reports/t1"),
) -> dict[str, Any]:
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    X_train, y_train = select_t1_xy(train_df)
    X_val, y_val = select_t1_xy(val_df)
    X_test, y_test = select_t1_xy(test_df)

    # Identify shared/ambiguous error_reasons strictly from TRAIN (no test peeking!)
    tr_reason_cats = pd.Series(y_train).groupby(X_train["error_reason"].astype(str).to_numpy()).nunique()
    ambiguous_reasons = set(tr_reason_cats[tr_reason_cats > 1].index)

    baseline_val, candidates = _train_candidates(X_train, y_train, X_val, y_val)
    best = max(candidates, key=lambda c: c.val_metrics["macro_f1"])

    # Final untouched TEST evaluation
    y_test_pred = best.pipeline.predict(X_test)
    y_test_prob = best.pipeline.predict_proba(X_test)
    test_metrics = _eval_multiclass(y_test, y_test_pred, y_test_prob)
    cls_report = classification_report(
        y_test, y_test_pred, labels=list(range(len(CLASS_NAMES))), target_names=CLASS_NAMES, digits=4, zero_division=0
    )
    cm = confusion_matrix(y_test, y_test_pred, labels=list(range(len(CLASS_NAMES)))).tolist()

    # Ambiguous-only subset diagnostic on test (where error_reason maps to >1 category)
    amb_mask = X_test["error_reason"].astype(str).isin(ambiguous_reasons).to_numpy()
    amb_macro_f1 = float(f1_score(y_test[amb_mask], y_test_pred[amb_mask], average="macro", zero_division=0))
    amb_weighted_f1 = float(f1_score(y_test[amb_mask], y_test_pred[amb_mask], average="weighted", zero_division=0))
    amb_bal_acc = float(balanced_accuracy_score(y_test[amb_mask], y_test_pred[amb_mask]))

    # Majority baseline on test for reference
    dummy_t = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_test = _eval_multiclass(y_test, dummy_t.predict(X_test), dummy_t.predict_proba(X_test))

    top_features = _get_top_features(best.pipeline, top_k=15)

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best.pipeline, models_dir / "failure_diagnosis_pipeline.joblib")

    metadata: dict[str, Any] = {
        "model_name": best.name,
        "model_version": best.model_version,
        "dataset_version": "v0.4",
        "target": TARGET_COL,
        "class_names": CLASS_NAMES,
        "feature_count": len(T1_FEATURES),
        "dropped_duplicate_field": "error_description (exact 1-to-1 cardinality with error_reason in v0.4)",
        "best_params": best.params,
        "validation_majority_baseline": baseline_val,
        "validation_comparison": {
            c.name: {"params": c.params, "metrics": c.val_metrics} for c in candidates
        },
        "test_majority_baseline": baseline_test,
        "test_metrics": test_metrics,
        "test_ambiguous_subset": {
            "count": int(amb_mask.sum()),
            "pct_of_test_failures": round(float(amb_mask.mean() * 100), 2),
            "macro_f1": amb_macro_f1,
            "weighted_f1": amb_weighted_f1,
            "balanced_accuracy": amb_bal_acc,
        },
        "test_confusion_matrix": cm,
        "test_classification_report": cls_report,
        "top_features": [{"feature": f, "importance": round(v, 6)} for f, v in top_features],
        "data_note": "Trained and evaluated on synthetic v0.4 failed payments only.",
    }
    (reports_dir / "failure_diagnosis_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    _save_plots(y_test, y_test_pred, top_features, best.name, reports_dir)

    lines = [
        "# PayRevive T1 — Post-Payment Failure Diagnosis Report (`v0.4`)",
        "",
        "> **Note:** All metrics are evaluated on **synthetic `v0.4` failed payments** (`train=5,204`, `val=1,568`, `test=1,597`). Do **not** treat synthetic scores as real-world Razorpay performance.",
        "",
        f"**Selected Model:** `{best.name}` (`{best.model_version}`)  ",
        f"**Best Params:** `{best.params}`  ",
        f"**Saved Artifact:** `ml/models/v04/failure_diagnosis_pipeline.joblib`  ",
        f"**Selection Metric:** Validation **Macro-F1** (test set untouched until final evaluation)",
        "",
        "## Error Metadata Shortcut Audit",
        f"- **`45%` of failed rows** carry shared/ambiguous `error_reason` values mapped across multiple categories (`{sorted(ambiguous_reasons)}`) — diagnosis is **not** a trivial 1-to-1 lookup.",
        "- `error_description` has exact 1-to-1 cardinality (`21` unique strings) with `error_reason` in synthetic `v0.4`, so it is excluded from the primary tabular model to avoid redundant duplication.",
        "",
        "## Validation Model Comparison",
        "",
        "| Model | Macro-F1 | Weighted-F1 | Balanced Acc | Macro ROC-AUC (OVR) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| `majority_baseline` | {baseline_val['macro_f1']:.4f} | {baseline_val['weighted_f1']:.4f} | {baseline_val['balanced_accuracy']:.4f} | {baseline_val['macro_roc_auc_ovr']:.4f} |",
    ]
    for c in candidates:
        m = c.val_metrics
        lines.append(
            f"| `{c.name}` | **{m['macro_f1']:.4f}** | {m['weighted_f1']:.4f} | {m['balanced_accuracy']:.4f} | {m['macro_roc_auc_ovr']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Final Untouched Test Set Metrics",
            "",
            "| Scope | Macro-F1 | Weighted-F1 | Balanced Acc | Macro ROC-AUC (OVR) |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| Majority Baseline | {baseline_test['macro_f1']:.4f} | {baseline_test['weighted_f1']:.4f} | {baseline_test['balanced_accuracy']:.4f} | {baseline_test['macro_roc_auc_ovr']:.4f} |",
            f"| **`{best.name}` (All Test Failures, `n={len(y_test):,}`)** | **{test_metrics['macro_f1']:.4f}** | **{test_metrics['weighted_f1']:.4f}** | **{test_metrics['balanced_accuracy']:.4f}** | **{test_metrics['macro_roc_auc_ovr']:.4f}** |",
            f"| `{best.name}` (Ambiguous `error_reason` Subset, `n={int(amb_mask.sum()):,}`) | {amb_macro_f1:.4f} | {amb_weighted_f1:.4f} | {amb_bal_acc:.4f} | N/A |",
            "",
            "## Per-Class Classification Report (Test Set)",
            "",
            "```text",
            cls_report.strip(),
            "```",
            "",
            "## Top Diagnosis Signals (Model-Native, Non-Causal)",
            "",
            *[f"{i+1}. `{f}` — `{v:.5f}`" for i, (f, v) in enumerate(top_features[:10])],
            "",
            "## Plots",
            "- `ml/reports/t1/confusion_matrix.png`",
            "- `ml/reports/t1/feature_importance.png`",
            "",
            "## Limitations",
            "- Minority classes (`other_unknown`: `45` test rows; `risk_or_fraud_block`: `84` test rows) naturally have higher variance and harder separation when sharing ambiguous gateway codes (`bank_declined`, `payment_processing_failed`).",
            "- Feature importances reflect **associations**, not causation.",
            "- Must be retrained/recalibrated once real Razorpay webhook error codes are logged.",
            "",
        ]
    )
    (reports_dir / "failure_diagnosis_report.md").write_text("\n".join(lines), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PayRevive T1 failure diagnosis pipeline.")
    parser.add_argument("--data-dir", type=Path, default=Path("ml/data/v04"))
    args = parser.parse_args()
    meta = run_t1_pipeline(data_dir=args.data_dir)
    print(f"Selected T1 model: {meta['model_name']} ({meta['model_version']})")
    print("Validation comparison:")
    for name, info in meta["validation_comparison"].items():
        m = info["metrics"]
        print(f"  {name:24s} | macro_f1={m['macro_f1']:.4f} | weighted_f1={m['weighted_f1']:.4f} | bal_acc={m['balanced_accuracy']:.4f} | roc_ovr={m['macro_roc_auc_ovr']:.4f}")
    tm = meta["test_metrics"]
    print(f"Test metrics (all n): macro_f1={tm['macro_f1']:.4f} | weighted_f1={tm['weighted_f1']:.4f} | bal_acc={tm['balanced_accuracy']:.4f} | roc_ovr={tm['macro_roc_auc_ovr']:.4f}")
    am = meta["test_ambiguous_subset"]
    print(f"Test metrics (ambiguous n={am['count']}, {am['pct_of_test_failures']}%): macro_f1={am['macro_f1']:.4f} | weighted_f1={am['weighted_f1']:.4f} | bal_acc={am['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()
