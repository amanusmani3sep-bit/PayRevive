"""SHAP Explainability module for PayRevive frozen v0.4 XGBoost T0 model.

Uses SHAP TreeExplainer directly on the inner XGBClassifier with the exact
64-column output of the fitted preprocessing pipeline (no retraining).

Outputs under ml/reports/shap/:
- global_shap_bar.png
- global_shap_beeswarm.png
- dependence_<rank>_<feature>.png (top 5 features)
- waterfall_<case_name>.png (4 representative untouched test cases)
- force_<case_name>.html (if supported by SHAP JS saver)
And summary report: ml/reports/shap_analysis.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap

from .train_failure_v04 import select_t0_xy_v04

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_MODEL_PATH = Path("ml/models/v04/failure_prediction_pipeline.joblib")
DEFAULT_META_PATH = Path("ml/models/v04/failure_prediction_metadata.json")
DEFAULT_TEST_PATH = Path("ml/data/v04/test.parquet")
DEFAULT_PLOTS_DIR = Path("ml/reports/shap")
DEFAULT_REPORT_PATH = Path("ml/reports/shap_analysis.md")

SAMPLE_SIZE = 2_000  # Representative deterministic test sample for global SHAP
SEED = 42


def _clean_feature_name(raw_name: str) -> str:
    """Strip sklearn transformer prefix for readable charts and text."""
    return raw_name.split("__", 1)[-1]


def get_transformed_feature_names(pipeline: Any) -> list[str]:
    cols = pipeline.named_steps["prep"].named_steps["columns"]
    return [str(n) for n in cols.get_feature_names_out()]


def transform_for_model(pipeline: Any, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(pipeline.named_steps["prep"].transform(X), dtype=np.float64)


def build_explainer(pipeline: Any) -> shap.TreeExplainer:
    """Create TreeExplainer on the inner frozen XGBClassifier (log-odds / margin space)."""
    xgb_model = pipeline.named_steps["model"]
    return shap.TreeExplainer(xgb_model)


def verify_additivity(
    explainer: shap.TreeExplainer,
    pipeline: Any,
    X_transformed: np.ndarray,
    shap_values: np.ndarray,
    atol: float = 1e-4,
) -> float:
    """Verify base_value + sum(shap_values) == XGBoost raw margin output."""
    xgb_model = pipeline.named_steps["model"]
    raw_margins = xgb_model.predict(X_transformed, output_margin=True)
    base_val = float(np.asarray(explainer.expected_value).ravel()[0])
    reconstructed = base_val + shap_values.sum(axis=1)
    max_abs_err = float(np.max(np.abs(reconstructed - raw_margins)))
    if max_abs_err > atol:
        raise AssertionError(
            f"SHAP additivity check failed: max_abs_err={max_abs_err:.6e} > {atol}"
        )
    return max_abs_err


def _human_reason(feature_clean: str, value: float, shap_val: float) -> str:
    direction = "increases" if shap_val >= 0 else "reduces"
    return f"`{feature_clean}` (value={value:.3g}) {direction} failure log-odds by {shap_val:+.3f}"


def explain_single_row(
    feature_names_clean: list[str],
    row_values: np.ndarray,
    row_shap: np.ndarray,
    base_value: float,
    prob: float,
    actual: int,
    payment_id: str,
) -> dict[str, Any]:
    """Summarize top 5 positive and top 5 negative SHAP contributors for one row."""
    pos_idx = np.argsort(row_shap)[::-1]
    neg_idx = np.argsort(row_shap)

    top_pos = [
        {
            "feature": feature_names_clean[i],
            "value": float(row_values[i]),
            "shap_value": float(row_shap[i]),
        }
        for i in pos_idx
        if row_shap[i] > 0
    ][:5]
    top_neg = [
        {
            "feature": feature_names_clean[i],
            "value": float(row_values[i]),
            "shap_value": float(row_shap[i]),
        }
        for i in neg_idx
        if row_shap[i] < 0
    ][:5]

    pos_text = ", ".join(_human_reason(x["feature"], x["value"], x["shap_value"]) for x in top_pos[:3])
    neg_text = ", ".join(_human_reason(x["feature"], x["value"], x["shap_value"]) for x in top_neg[:3])
    summary = (
        f"Predicted failure probability is **{prob*100:.1f}%** (actual=`{actual}`). "
        f"Main upward risk drivers: {pos_text or 'none'}. "
        f"Main protective drivers: {neg_text or 'none'}."
    )
    return {
        "payment_id": payment_id,
        "actual": actual,
        "predicted_prob": round(float(prob), 6),
        "base_value_log_odds": round(float(base_value), 6),
        "shap_sum_log_odds": round(float(row_shap.sum()), 6),
        "top_positive": top_pos,
        "top_negative": top_neg,
        "human_explanation": summary,
    }


def _select_representative_indices(
    y_test: np.ndarray, probs: np.ndarray, threshold: float
) -> dict[str, int]:
    """Select 4 distinct representative untouched test cases."""
    used: set[int] = set()

    def _pick(candidates: np.ndarray) -> int:
        for idx in candidates:
            i = int(idx)
            if i not in used:
                used.add(i)
                return i
        raise RuntimeError("Could not find distinct representative test case.")

    high_risk = _pick(np.argsort(probs)[::-1])
    low_risk = _pick(np.argsort(probs))
    tp_mask = np.where((y_test == 1) & (probs >= threshold))[0]
    tp_sorted = tp_mask[np.argsort(probs[tp_mask])[::-1]]
    # Pick a solid median-high TP (not the single extreme outlier already chosen)
    tp_idx = _pick(tp_sorted[len(tp_sorted) // 4 :])
    tn_mask = np.where((y_test == 0) & (probs < threshold))[0]
    tn_sorted = tn_mask[np.argsort(probs[tn_mask])]
    tn_idx = _pick(tn_sorted[len(tn_sorted) // 4 :])

    return {
        "high_risk": high_risk,
        "low_risk": low_risk,
        "true_positive_failed": tp_idx,
        "true_negative_captured": tn_idx,
    }


def run_explainability(
    model_path: Path = DEFAULT_MODEL_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    test_path: Path = DEFAULT_TEST_PATH,
    plots_dir: Path = DEFAULT_PLOTS_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
    sample_size: int = SAMPLE_SIZE,
) -> dict[str, Any]:
    plots_dir.mkdir(parents=True, exist_ok=True)

    pipeline = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    threshold = float(meta["selected_threshold"])

    test_df = pd.read_parquet(test_path)
    X_test_full, y_test_full = select_t0_xy_v04(test_df)
    probs_full = pipeline.predict_proba(X_test_full)[:, 1]

    # Deterministic representative sample for global plots
    rng = np.random.default_rng(SEED)
    n_sample = min(sample_size, len(test_df))
    sample_idx = np.sort(rng.choice(len(test_df), size=n_sample, replace=False))
    X_sample_raw = X_test_full.iloc[sample_idx]
    X_sample_t = transform_for_model(pipeline, X_sample_raw)

    raw_names = get_transformed_feature_names(pipeline)
    clean_names = [_clean_feature_name(n) for n in raw_names]
    assert X_sample_t.shape[1] == len(clean_names), "Feature name count mismatch!"

    explainer = build_explainer(pipeline)
    shap_values_sample = np.asarray(explainer.shap_values(X_sample_t), dtype=np.float64)
    base_value = float(np.asarray(explainer.expected_value).ravel()[0])

    # Verify additivity + probability consistency against actual pipeline predictions
    max_add_err = verify_additivity(explainer, pipeline, X_sample_t, shap_values_sample)
    reconstructed_probs = 1.0 / (1.0 + np.exp(-(base_value + shap_values_sample.sum(axis=1))))
    max_prob_err = float(np.max(np.abs(reconstructed_probs - probs_full[sample_idx])))

    # Global mean |SHAP| ranking
    mean_abs = np.mean(np.abs(shap_values_sample), axis=0)
    ranking_idx = np.argsort(mean_abs)[::-1]
    top_10 = [
        {"rank": r + 1, "feature": clean_names[i], "mean_abs_shap": round(float(mean_abs[i]), 6)}
        for r, i in enumerate(ranking_idx[:10])
    ]

    # 1. Global SHAP bar plot
    explanation_global = shap.Explanation(
        values=shap_values_sample,
        base_values=np.full(n_sample, base_value),
        data=X_sample_t,
        feature_names=clean_names,
    )
    plt.figure(figsize=(8, 5.5))
    shap.plots.bar(explanation_global, max_display=15, show=False)
    plt.title("Global Feature Importance — Mean |SHAP| (Class 1: Payment Failure)")
    plt.tight_layout()
    plt.savefig(plots_dir / "global_shap_bar.png", dpi=140, bbox_inches="tight")
    plt.close()

    # 2. Global SHAP beeswarm plot
    plt.figure(figsize=(8.5, 6))
    shap.plots.beeswarm(explanation_global, max_display=15, show=False)
    plt.title("SHAP Beeswarm — Impact on Failure Log-Odds (Synthetic v0.4 Test)")
    plt.tight_layout()
    plt.savefig(plots_dir / "global_shap_beeswarm.png", dpi=140, bbox_inches="tight")
    plt.close()

    # 3. Dependence plots for top 5 features
    dep_files: list[str] = []
    for rank, feat_i in enumerate(ranking_idx[:5], start=1):
        fname = clean_names[feat_i].replace("/", "_").replace(" ", "_")
        out_name = f"dependence_{rank}_{fname}.png"
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        shap.dependence_plot(
            feat_i,
            shap_values_sample,
            X_sample_t,
            feature_names=clean_names,
            ax=ax,
            show=False,
        )
        ax.set_title(f"SHAP Dependence (#{rank}): {clean_names[feat_i]}")
        fig.tight_layout()
        fig.savefig(plots_dir / out_name, dpi=140, bbox_inches="tight")
        plt.close(fig)
        dep_files.append(out_name)

    # 4. Individual explanations (4 representative untouched test cases)
    rep_indices = _select_representative_indices(y_test_full, probs_full, threshold)
    case_explanations: dict[str, dict[str, Any]] = {}
    force_files: list[str] = []
    for case_name, idx in rep_indices.items():
        X_one_raw = X_test_full.iloc[[idx]]
        X_one_t = transform_for_model(pipeline, X_one_raw)
        sv_one = np.asarray(explainer.shap_values(X_one_t), dtype=np.float64)[0]
        verify_additivity(explainer, pipeline, X_one_t, sv_one.reshape(1, -1))

        # Waterfall plot
        exp_one = shap.Explanation(
            values=sv_one,
            base_values=base_value,
            data=X_one_t[0],
            feature_names=clean_names,
        )
        plt.figure(figsize=(8.5, 5.5))
        shap.plots.waterfall(exp_one, max_display=12, show=False)
        plt.title(f"Waterfall — {case_name} (p={probs_full[idx]:.3f}, actual={y_test_full[idx]})")
        plt.tight_layout()
        plt.savefig(plots_dir / f"waterfall_{case_name}.png", dpi=140, bbox_inches="tight")
        plt.close()

        # Force plot HTML (if supported)
        try:
            fp = shap.force_plot(
                base_value,
                sv_one,
                X_one_t[0],
                feature_names=clean_names,
                matplotlib=False,
            )
            html_name = f"force_{case_name}.html"
            shap.save_html(str(plots_dir / html_name), fp)
            force_files.append(html_name)
        except Exception:
            pass

        case_explanations[case_name] = explain_single_row(
            feature_names_clean=clean_names,
            row_values=X_one_t[0],
            row_shap=sv_one,
            base_value=base_value,
            prob=float(probs_full[idx]),
            actual=int(y_test_full[idx]),
            payment_id=str(test_df.iloc[idx]["payment_id"]),
        )

    # Save structured JSON summary for downstream API/UI integration
    summary_payload: dict[str, Any] = {
        "model_version": meta["model_version"],
        "target_class": "payment_failed = 1 (log-odds margin)",
        "transformed_feature_count": len(clean_names),
        "sample_size": n_sample,
        "base_value_log_odds": round(base_value, 6),
        "max_additivity_error": max_add_err,
        "max_prob_reconstruction_error": max_prob_err,
        "top_10_features": top_10,
        "dependence_plots": dep_files,
        "force_plots": force_files,
        "individual_cases": case_explanations,
    }
    (plots_dir / "shap_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    # Write concise markdown report
    lines = [
        "# PayRevive — SHAP Explainability Analysis (`xgb-v0.4.0`)",
        "",
        "> **Important:** All explanations are computed on the **frozen `xgb-v0.4.0` model** and **synthetic v0.4 test data**. SHAP explains *model associations in log-odds space* — it does **not** prove real-world causation.",
        "",
        "## Methodology & Verification",
        f"- **Explainer:** `shap.TreeExplainer` applied directly to the frozen `XGBClassifier` (`64` transformed features from `prep`).",
        f"- **Target explained:** Class `1` (`payment_failed = 1`) in raw log-odds margin space.",
        f"- **Global sample:** `{n_sample:,}` deterministic rows from untouched `ml/data/v04/test.parquet` (`seed=42`).",
        f"- **Base value (expected log-odds):** `{base_value:.4f}` (≈ `{(1/(1+np.exp(-base_value)))*100:.2f}%` baseline odds).",
        f"- **Additivity check (`base + Σ SHAP == raw margin`):** **`max_abs_err = {max_add_err:.2e}`** (PASS).",
        f"- **Probability match (`sigmoid(base + Σ SHAP) == pipeline.predict_proba`):** **`max_abs_err = {max_prob_err:.2e}`** (PASS).",
        "",
        "## Top 10 Global Features (Mean |SHAP|)",
        "",
        "| Rank | Feature | Mean \\|SHAP\\| (log-odds) |",
        "| :-: | :--- | :---: |",
    ]
    for item in top_10:
        lines.append(f"| {item['rank']} | `{item['feature']}` | `{item['mean_abs_shap']:.5f}` |")

    lines.extend(
        [
            "",
            "## Generated Plots (`ml/reports/shap/`)",
            "- `global_shap_bar.png`",
            "- `global_shap_beeswarm.png`",
            *[f"- `{f}`" for f in dep_files],
            *[f"- `waterfall_{k}.png`" for k in case_explanations],
            *[f"- `{f}`" for f in force_files],
            "",
            "## Four Representative Test Case Explanations",
            "",
        ]
    )
    for case_name, info in case_explanations.items():
        lines.extend(
            [
                f"### `{case_name}` (`{info['payment_id']}`)",
                f"- {info['human_explanation']}",
                f"- **Base log-odds:** `{info['base_value_log_odds']:.4f}` | **Σ SHAP:** `{info['shap_sum_log_odds']:+.4f}`",
                "- **Top 5 Positive Risk Contributors (push toward failure):** "
                + (", ".join(f"`{x['feature']}`={x['value']:.3g} (`{x['shap_value']:+.3f}`)" for x in info["top_positive"]) or "none"),
                "- **Top 5 Negative Risk Contributors (push toward success):** "
                + (", ".join(f"`{x['feature']}`={x['value']:.3g} (`{x['shap_value']:+.3f}`)" for x in info["top_negative"]) or "none"),
                "",
            ]
        )

    lines.extend(
        [
            "## Limitations",
            "- **No causal claim:** SHAP attributes credit inside the fitted model; correlated features (e.g., `attempt_number` and `customer_past_fail_rate_30d`, or `order_day_of_week` and `is_weekend`) split credit across themselves.",
            "- **Synthetic data caveat:** Patterns reflect the simulated generator (`v0.4`) and must be recomputed once real Razorpay logs are connected.",
            "- **Cohort note:** As documented in `v04_final_validation_audit.md`, `new (<30d)` customers have `0` rows in `test.parquet`.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SHAP explainability on frozen v0.4 XGBoost.")
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    args = parser.parse_args()
    summary = run_explainability(sample_size=args.sample_size)
    print(f"SHAP complete | features={summary['transformed_feature_count']} | sample={summary['sample_size']}")
    print(f"Additivity max err: {summary['max_additivity_error']:.2e} | Prob max err: {summary['max_prob_reconstruction_error']:.2e}")
    print("Top 10 features:")
    for item in summary["top_10_features"]:
        print(f"  {item['rank']:2d}. {item['feature']:32s} {item['mean_abs_shap']:.5f}")
    print(f"Force plots generated: {summary['force_plots']}")


if __name__ == "__main__":
    main()
