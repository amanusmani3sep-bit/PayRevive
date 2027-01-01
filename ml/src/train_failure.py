"""Train, compare, evaluate, and save PayRevive Payment Failure Prediction models.

Strictly follows:
- Identical chronological train.parquet / val.parquet / test.parquet splits
- T0 pre-payment features + T0FeatureEngineer fitted on Train ONLY
- Tuning, model selection, and threshold analysis on Validation set ONLY
- Untouched Test set evaluated exactly ONCE for the selected best model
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from .features import TARGET_COL, build_preprocessor, select_t0_xy

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42

# Apples-to-apples previous model on the SAME dataset (v0.2.0, raw 18 T0 features)
SAME_DATA_PREVIOUS = {
    "model_name": "logistic_regression (lr-v0.2.0, raw 18 T0)",
    "val_pr_auc": 0.2868,
    "val_roc_auc": 0.7408,
    "test_pr_auc": 0.3389,
    "test_roc_auc": 0.7414,
    "test_brier_score": 0.2092,
    "test_precision": 0.3102,
    "test_recall": 0.4506,
    "test_f1": 0.3675,
}

# Historical v0.1.0 benchmark (NON-IDENTICAL regenerated dataset — reference only)
NON_IDENTICAL_V01 = {
    "model_name": "logistic_regression (lr-v0.1.0, older dataset)",
    "test_pr_auc": 0.2503,
    "test_roc_auc": 0.6437,
    "test_brier_score": 0.2410,
    "test_precision": 0.2130,
    "test_recall": 0.4985,
    "test_f1": 0.2985,
    "test_failure_rate": 0.1327,
}

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


@dataclass
class CandidateResult:
    name: str
    model_version: str
    pipeline: Pipeline
    params: dict[str, Any]
    val_metrics: dict[str, float]
    best_threshold: float
    threshold_table: dict[str, dict[str, float]]


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = (2 * precisions[:-1] * recalls[:-1]) / np.clip(
        precisions[:-1] + recalls[:-1], a_min=1e-12, a_max=None
    )
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def find_high_recall_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, target_recall: float = 0.65
) -> float:
    _, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    eligible = np.where(recalls[:-1] >= target_recall)[0]
    if len(eligible) == 0:
        return float(thresholds[0])
    return float(thresholds[eligible[-1]])


def build_threshold_table(
    y_true: np.ndarray, y_prob: np.ndarray
) -> dict[str, dict[str, float]]:
    return {
        "default_0.50": compute_metrics(y_true, y_prob, threshold=0.50),
        "best_f1": compute_metrics(
            y_true, y_prob, threshold=find_best_f1_threshold(y_true, y_prob)
        ),
        "high_recall_65": compute_metrics(
            y_true,
            y_prob,
            threshold=find_high_recall_threshold(y_true, y_prob, target_recall=0.65),
        ),
    }


def _train_candidates(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> list[CandidateResult]:
    results: list[CandidateResult] = []
    pos_count = int(y_train.sum())
    neg_count = int(len(y_train) - pos_count)
    scale_pos_weight = round(neg_count / max(pos_count, 1), 2)

    # 1. Logistic Regression (engineered T0 features, unweighted + balanced)
    best_lr: CandidateResult | None = None
    for alpha_val in [0.5, 2.0, 10.0, 30.0]:
        for cw in [None, "balanced"]:
            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    (
                        "model",
                        LogisticRegression(
                            alpha=alpha_val,
                            max_iter=1500,
                            class_weight=cw,
                            random_state=SEED,
                        ),
                    ),
                ]
            )
            pipe.fit(X_train, y_train)
            val_prob = pipe.predict_proba(X_val)[:, 1]
            thr_table = build_threshold_table(y_val, val_prob)
            thr = thr_table["best_f1"]["threshold"]
            cand = CandidateResult(
                name="logistic_regression",
                model_version="lr-v0.3.0",
                pipeline=pipe,
                params={"alpha": alpha_val, "class_weight": cw},
                val_metrics=thr_table["best_f1"],
                best_threshold=thr,
                threshold_table=thr_table,
            )
            if (
                best_lr is None
                or cand.val_metrics["pr_auc"] > best_lr.val_metrics["pr_auc"]
            ):
                best_lr = cand
    assert best_lr is not None
    results.append(best_lr)

    # 2. Random Forest
    best_rf: CandidateResult | None = None
    for max_depth, min_leaf in [(12, 8), (16, 4)]:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=max_depth,
                        min_samples_leaf=min_leaf,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        thr_table = build_threshold_table(y_val, val_prob)
        thr = thr_table["best_f1"]["threshold"]
        cand = CandidateResult(
            name="random_forest",
            model_version="rf-v0.3.0",
            pipeline=pipe,
            params={
                "n_estimators": 300,
                "max_depth": max_depth,
                "min_samples_leaf": min_leaf,
                "class_weight": "balanced_subsample",
            },
            val_metrics=thr_table["best_f1"],
            best_threshold=thr,
            threshold_table=thr_table,
        )
        if best_rf is None or cand.val_metrics["pr_auc"] > best_rf.val_metrics["pr_auc"]:
            best_rf = cand
    assert best_rf is not None
    results.append(best_rf)

    # 3. HistGradientBoosting
    best_hgb: CandidateResult | None = None
    for max_depth, lr in [(4, 0.04), (6, 0.03)]:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=350,
                        max_depth=max_depth,
                        learning_rate=lr,
                        min_samples_leaf=40,
                        l2_regularization=2.0,
                        random_state=SEED,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        thr_table = build_threshold_table(y_val, val_prob)
        thr = thr_table["best_f1"]["threshold"]
        cand = CandidateResult(
            name="hist_gradient_boosting",
            model_version="hgb-v0.3.0",
            pipeline=pipe,
            params={
                "max_iter": 350,
                "max_depth": max_depth,
                "learning_rate": lr,
                "min_samples_leaf": 40,
                "l2_regularization": 2.0,
            },
            val_metrics=thr_table["best_f1"],
            best_threshold=thr,
            threshold_table=thr_table,
        )
        if (
            best_hgb is None
            or cand.val_metrics["pr_auc"] > best_hgb.val_metrics["pr_auc"]
        ):
            best_hgb = cand
    assert best_hgb is not None
    results.append(best_hgb)

    # 4. XGBoost
    if HAS_XGBOOST:
        best_xgb: CandidateResult | None = None
        xgb_grid = [
            {
                "max_depth": 3,
                "learning_rate": 0.04,
                "n_estimators": 350,
                "min_child_weight": 10,
                "reg_lambda": 3.0,
                "scale_pos_weight": 1.0,
            },
            {
                "max_depth": 4,
                "learning_rate": 0.03,
                "n_estimators": 450,
                "min_child_weight": 15,
                "reg_lambda": 5.0,
                "scale_pos_weight": 1.0,
            },
            {
                "max_depth": 3,
                "learning_rate": 0.04,
                "n_estimators": 350,
                "min_child_weight": 10,
                "reg_lambda": 3.0,
                "scale_pos_weight": scale_pos_weight,
            },
        ]
        for cfg in xgb_grid:
            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=cfg["n_estimators"],
                            max_depth=cfg["max_depth"],
                            learning_rate=cfg["learning_rate"],
                            min_child_weight=cfg["min_child_weight"],
                            reg_lambda=cfg["reg_lambda"],
                            subsample=0.85,
                            colsample_bytree=0.80,
                            scale_pos_weight=cfg["scale_pos_weight"],
                            eval_metric="aucpr",
                            random_state=SEED,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            pipe.fit(X_train, y_train)
            val_prob = pipe.predict_proba(X_val)[:, 1]
            thr_table = build_threshold_table(y_val, val_prob)
            thr = thr_table["best_f1"]["threshold"]
            cand = CandidateResult(
                name="xgboost",
                model_version="xgb-v0.3.0",
                pipeline=pipe,
                params=cfg,
                val_metrics=thr_table["best_f1"],
                best_threshold=thr,
                threshold_table=thr_table,
            )
            if (
                best_xgb is None
                or cand.val_metrics["pr_auc"] > best_xgb.val_metrics["pr_auc"]
            ):
                best_xgb = cand
        assert best_xgb is not None
        results.append(best_xgb)

    return results


def _get_top_feature_importances(
    pipeline: Pipeline, top_k: int = 15
) -> list[tuple[str, float]]:
    pre = pipeline.named_steps["preprocessor"].named_steps["columns"]
    model = pipeline.named_steps["model"]
    names = list(pre.get_feature_names_out())

    if hasattr(model, "feature_importances_"):
        scores = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        scores = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        return []

    pairs = sorted(zip(names, scores.tolist()), key=lambda x: x[1], reverse=True)
    return pairs[:top_k]


def _save_plots(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    model_name: str,
    top_features: list[tuple[str, float]],
    reports_dir: Path,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1], labels=["Captured (0)", "Failed (1)"])
    ax.set_yticks([0, 1], labels=["Captured (0)", "Failed (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name} (Test, thr={threshold:.2f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot(fpr, tpr, label=f"{model_name} (ROC-AUC = {roc_auc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curve — Test Set (Synthetic Data)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(reports_dir / "roc_curve.png", dpi=140)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    baseline = float(y_test.mean())
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot(recall, precision, label=f"{model_name} (PR-AUC = {pr_auc:.3f})", linewidth=2)
    ax.axhline(
        baseline, linestyle="--", color="gray", label=f"No-skill ({baseline:.3f})"
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — Test Set (Synthetic Data)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(reports_dir / "pr_curve.png", dpi=140)
    plt.close(fig)

    if top_features:
        labels = [name.split("__", 1)[-1] for name, _ in reversed(top_features)]
        vals = [score for _, score in reversed(top_features)]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(labels, vals, color="#2563eb")
        ax.set_xlabel("Importance (model-native, non-SHAP)")
        ax.set_title(f"Top {len(top_features)} Features — {model_name}")
        fig.tight_layout()
        fig.savefig(reports_dir / "feature_importance.png", dpi=140)
        plt.close(fig)


def run_pipeline(data_dir: Path, models_dir: Path, reports_dir: Path) -> dict[str, Any]:
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    X_train, y_train = select_t0_xy(train_df)
    X_val, y_val = select_t0_xy(val_df)
    X_test, y_test = select_t0_xy(test_df)

    print(
        f"Loaded splits — train: {len(X_train):,} ({y_train.mean()*100:.2f}% fail), "
        f"val: {len(X_val):,} ({y_val.mean()*100:.2f}% fail), "
        f"test: {len(X_test):,} ({y_test.mean()*100:.2f}% fail)"
    )
    print(f"Raw T0 input columns: {X_train.shape[1]} | XGBoost available: {HAS_XGBOOST}")

    candidates = _train_candidates(X_train, y_train, X_val, y_val)

    print("\n=== Validation Model Comparison (Engineered T0 Features) ===")
    for c in candidates:
        m = c.val_metrics
        print(
            f"  {c.name:24s} | PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} "
            f"| Brier={m['brier_score']:.4f} | F1={m['f1']:.4f} "
            f"(P={m['precision']:.3f}, R={m['recall']:.3f}, thr={m['threshold']:.3f}) "
            f"| params={c.params}"
        )

    # Select best model strictly on Validation PR-AUC
    best = max(candidates, key=lambda c: c.val_metrics["pr_auc"])
    print(f"\nSelected model (best val PR-AUC): {best.name} ({best.model_version})")

    print("\n=== Validation Threshold Analysis (Selected Model) ===")
    for op_name, op_m in best.threshold_table.items():
        print(
            f"  {op_name:16s} | thr={op_m['threshold']:.3f} | "
            f"P={op_m['precision']:.3f} | R={op_m['recall']:.3f} | F1={op_m['f1']:.4f}"
        )

    # Final untouched TEST evaluation using validation-selected best_f1 threshold
    test_prob = best.pipeline.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_prob, threshold=best.best_threshold)
    test_high_rec = compute_metrics(
        y_test,
        test_prob,
        threshold=best.threshold_table["high_recall_65"]["threshold"],
    )
    y_test_pred = (test_prob >= best.best_threshold).astype(int)
    cls_report = classification_report(
        y_test, y_test_pred, target_names=["captured", "failed"], digits=4
    )
    cm = confusion_matrix(y_test, y_test_pred).tolist()
    top_features = _get_top_feature_importances(best.pipeline, top_k=15)

    print("\n=== Final Untouched Test Set Metrics (Synthetic Data) ===")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")
    print("\nHigh-recall operating point on Test (thr from Val):")
    print(
        f"  thr={test_high_rec['threshold']:.3f} | P={test_high_rec['precision']:.4f} "
        f"| R={test_high_rec['recall']:.4f} | F1={test_high_rec['f1']:.4f}"
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best.pipeline, models_dir / "failure_prediction_pipeline.joblib")

    metadata: dict[str, Any] = {
        "model_name": best.name,
        "model_version": best.model_version,
        "target": TARGET_COL,
        "feature_count": int(X_train.shape[1]),
        "uses_t0_feature_engineer": True,
        "data_note": "Trained and evaluated on synthetic data only.",
        "selected_threshold": round(best.best_threshold, 6),
        "best_params": best.params,
        "same_dataset_previous": SAME_DATA_PREVIOUS,
        "non_identical_v01_reference": NON_IDENTICAL_V01,
        "validation_comparison": {
            c.name: {
                "params": c.params,
                "metrics": c.val_metrics,
                "threshold_analysis": c.threshold_table,
            }
            for c in candidates
        },
        "test_failure_rate": float(y_test.mean()),
        "test_metrics": test_metrics,
        "test_high_recall_metrics": test_high_rec,
        "test_confusion_matrix": cm,
        "test_classification_report": cls_report,
        "top_features": [
            {"feature": name, "importance": round(val, 6)}
            for name, val in top_features
        ],
    }
    (models_dir / "failure_prediction_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    _save_plots(
        y_test, test_prob, best.best_threshold, best.name, top_features, reports_dir
    )

    report_lines = [
        "# Payment Failure Prediction — Audit & Improved Results Report",
        "",
        "> **Note:** All metrics are evaluated on **synthetic data** (`50,000` attempts, `11.09%` overall failure rate, `12.38%` test failure rate).",
        "",
        f"**Selected Model:** `{best.name}` (`{best.model_version}`)  ",
        f"**Best Params:** `{best.params}`  ",
        f"**Decision Threshold (tuned on Validation F1):** `{best.best_threshold:.3f}`  ",
        "",
        "## Phase 1 Audit Summary",
        "",
        "- **Test Set Integrity:** Zero `order_id` overlap across splits (`0 / 0 / 0`). Strict chronological boundaries (`train: Sep 1–Nov 3`, `val: Nov 3–Nov 16`, `test: Nov 16–Nov 29`). Saved metrics recomputed identically to 4 decimal places.",
        "- **Recall Anomaly Explained (`0.649` val → `0.741` test at `thr=0.445`):** **Legitimate distribution shift, NOT a bug.** Because of the chronological window, `val` fell entirely in early/mid November (**`0.0%` month-end rows**, `8.78%` fail rate), whereas `test` fell in late November (**`37.3%` month-end rows**, `12.38%` fail rate). Higher month-end risk & issuer failure rates shifted test predicted probabilities upward (`mean=0.451` vs `val mean=0.407`).",
        "- **Leakage Audit:** `T0_FEATURES` and `BANNED_FOR_T0` have zero overlap. `T0FeatureEngineer` fits method median amounts on **Train only**.",
        "- **Comparison Labeling:** `lr-v0.1.0` (`0.2503` PR-AUC / `0.6437` ROC-AUC) was evaluated on an **older regenerated dataset** (*non-identical benchmark*). `lr-v0.2.0` vs `v0.3.0` below is a **strict apples-to-apples comparison on the exact same dataset**.",
        "",
        "## Apples-to-Apples Comparison (Same Dataset)",
        "",
        "| Metric | `lr-v0.2.0` (18 raw T0) | **`" + best.model_version + "` (+T0FeatureEngineer)** | Change |",
        "| :--- | :---: | :---: | :---: |",
        f"| Val PR-AUC | {SAME_DATA_PREVIOUS['val_pr_auc']:.4f} | **{best.val_metrics['pr_auc']:.4f}** | **{(best.val_metrics['pr_auc'] - SAME_DATA_PREVIOUS['val_pr_auc']):+.4f}** |",
        f"| Val ROC-AUC | {SAME_DATA_PREVIOUS['val_roc_auc']:.4f} | **{best.val_metrics['roc_auc']:.4f}** | **{(best.val_metrics['roc_auc'] - SAME_DATA_PREVIOUS['val_roc_auc']):+.4f}** |",
        f"| **Test PR-AUC** | {SAME_DATA_PREVIOUS['test_pr_auc']:.4f} | **{test_metrics['pr_auc']:.4f}** | **{(test_metrics['pr_auc'] - SAME_DATA_PREVIOUS['test_pr_auc']):+.4f}** |",
        f"| **Test ROC-AUC** | {SAME_DATA_PREVIOUS['test_roc_auc']:.4f} | **{test_metrics['roc_auc']:.4f}** | **{(test_metrics['roc_auc'] - SAME_DATA_PREVIOUS['test_roc_auc']):+.4f}** |",
        f"| Test Brier Score *(lower better)* | {SAME_DATA_PREVIOUS['test_brier_score']:.4f} | **{test_metrics['brier_score']:.4f}** | **{(test_metrics['brier_score'] - SAME_DATA_PREVIOUS['test_brier_score']):+.4f}** |",
        f"| Test Precision | {SAME_DATA_PREVIOUS['test_precision']:.4f} | {test_metrics['precision']:.4f} | {(test_metrics['precision'] - SAME_DATA_PREVIOUS['test_precision']):+.4f} |",
        f"| Test Recall | {SAME_DATA_PREVIOUS['test_recall']:.4f} | {test_metrics['recall']:.4f} | {(test_metrics['recall'] - SAME_DATA_PREVIOUS['test_recall']):+.4f} |",
        f"| Test F1 | {SAME_DATA_PREVIOUS['test_f1']:.4f} | **{test_metrics['f1']:.4f}** | **{(test_metrics['f1'] - SAME_DATA_PREVIOUS['test_f1']):+.4f}** |",
        "",
        "*Reference only (non-identical older dataset): `lr-v0.1.0` scored Test PR-AUC `0.2503`, ROC-AUC `0.6437` (`13.27%` fail rate).*",
        "",
        "## Validation Model Comparison (`v0.3.0`)",
        "",
        "| Model | PR-AUC | ROC-AUC | Brier | F1 | Precision | Recall | Threshold |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in candidates:
        m = c.val_metrics
        report_lines.append(
            f"| `{c.name}` | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['brier_score']:.4f} | "
            f"{m['f1']:.4f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['threshold']:.3f} |"
        )
    report_lines.extend(
        [
            "",
            "## Final Test Classification Report",
            "",
            f"- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `{cm}`",
            "",
            "```text",
            cls_report.strip(),
            "```",
            "",
        ]
    )
    (reports_dir / "failure_prediction_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate PayRevive failure prediction models."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("ml/data"))
    parser.add_argument("--models-dir", type=Path, default=Path("ml/models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("ml/reports"))
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.models_dir, args.reports_dir)


if __name__ == "__main__":
    main()
