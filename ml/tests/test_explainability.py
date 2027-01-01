"""Automated tests for SHAP explainability shape, consistency, and additivity."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.src.explainability import (
    build_explainer,
    get_transformed_feature_names,
    transform_for_model,
    verify_additivity,
)
from ml.src.train_failure_v04 import select_t0_xy_v04


def test_shap_output_shape_additivity_and_prob_match() -> None:
    pipe = joblib.load(Path("ml/models/v04/failure_prediction_pipeline.joblib"))
    test_df = pd.read_parquet(Path("ml/data/v04/test.parquet")).head(40)
    X_raw, _ = select_t0_xy_v04(test_df)
    X_t = transform_for_model(pipe, X_raw)
    names = get_transformed_feature_names(pipe)

    explainer = build_explainer(pipe)
    sv = np.asarray(explainer.shap_values(X_t), dtype=np.float64)
    assert sv.shape == (40, len(names))
    assert np.isfinite(sv).all()

    max_err = verify_additivity(explainer, pipe, X_t, sv, atol=1e-4)
    assert max_err < 1e-4

    base_val = float(np.asarray(explainer.expected_value).ravel()[0])
    reconstructed_probs = 1.0 / (1.0 + np.exp(-(base_val + sv.sum(axis=1))))
    actual_probs = pipe.predict_proba(X_raw)[:, 1]
    assert np.max(np.abs(reconstructed_probs - actual_probs)) < 1e-4


def test_shap_artifacts_and_report_exist() -> None:
    shap_dir = Path("ml/reports/shap")
    assert (shap_dir / "global_shap_bar.png").exists()
    assert (shap_dir / "global_shap_beeswarm.png").exists()
    assert (shap_dir / "shap_summary.json").exists()
    assert Path("ml/reports/shap_analysis.md").exists()

    summary = json.loads((shap_dir / "shap_summary.json").read_text(encoding="utf-8"))
    assert len(summary["top_10_features"]) == 10
    assert len(summary["individual_cases"]) == 4
    assert summary["max_additivity_error"] < 1e-4
    assert summary["max_prob_reconstruction_error"] < 1e-4
    assert len(summary["dependence_plots"]) == 5
