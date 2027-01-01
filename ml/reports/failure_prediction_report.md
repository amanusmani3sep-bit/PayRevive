# Payment Failure Prediction — Audit & Improved Results Report

> **Note:** All metrics are evaluated on **synthetic data** (`50,000` attempts, `11.09%` overall failure rate, `12.38%` test failure rate).

**Selected Model:** `logistic_regression` (`lr-v0.3.0`)  
**Best Params:** `{'alpha': 30.0, 'class_weight': 'balanced'}`  
**Decision Threshold (tuned on Validation F1):** `0.653`  

## Phase 1 Audit Summary

- **Test Set Integrity:** Zero `order_id` overlap across splits (`0 / 0 / 0`). Strict chronological boundaries (`train: Sep 1–Nov 3`, `val: Nov 3–Nov 16`, `test: Nov 16–Nov 29`). Saved metrics recomputed identically to 4 decimal places.
- **Recall Anomaly Explained (`0.649` val → `0.741` test at `thr=0.445`):** **Legitimate distribution shift, NOT a bug.** Because of the chronological window, `val` fell entirely in early/mid November (**`0.0%` month-end rows**, `8.78%` fail rate), whereas `test` fell in late November (**`37.3%` month-end rows**, `12.38%` fail rate). Higher month-end risk & issuer failure rates shifted test predicted probabilities upward (`mean=0.451` vs `val mean=0.407`).
- **Leakage Audit:** `T0_FEATURES` and `BANNED_FOR_T0` have zero overlap. `T0FeatureEngineer` fits method median amounts on **Train only**.
- **Comparison Labeling:** `lr-v0.1.0` (`0.2503` PR-AUC / `0.6437` ROC-AUC) was evaluated on an **older regenerated dataset** (*non-identical benchmark*). `lr-v0.2.0` vs `v0.3.0` below is a **strict apples-to-apples comparison on the exact same dataset**.

## Apples-to-Apples Comparison (Same Dataset)

| Metric | `lr-v0.2.0` (18 raw T0) | **`lr-v0.3.0` (+T0FeatureEngineer)** | Change |
| :--- | :---: | :---: | :---: |
| Val PR-AUC | 0.2868 | **0.2958** | **+0.0090** |
| Val ROC-AUC | 0.7408 | **0.7471** | **+0.0063** |
| **Test PR-AUC** | 0.3389 | **0.3543** | **+0.0154** |
| **Test ROC-AUC** | 0.7414 | **0.7517** | **+0.0103** |
| Test Brier Score *(lower better)* | 0.2092 | **0.2054** | **-0.0038** |
| Test Precision | 0.3102 | 0.3493 | +0.0391 |
| Test Recall | 0.4506 | 0.4217 | -0.0289 |
| Test F1 | 0.3675 | **0.3821** | **+0.0146** |

*Reference only (non-identical older dataset): `lr-v0.1.0` scored Test PR-AUC `0.2503`, ROC-AUC `0.6437` (`13.27%` fail rate).*

## Validation Model Comparison (`v0.3.0`)

| Model | PR-AUC | ROC-AUC | Brier | F1 | Precision | Recall | Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `logistic_regression` | 0.2958 | 0.7471 | 0.1799 | 0.3264 | 0.310 | 0.345 | 0.653 |
| `random_forest` | 0.2773 | 0.7413 | 0.1558 | 0.3260 | 0.247 | 0.478 | 0.490 |
| `hist_gradient_boosting` | 0.2830 | 0.7483 | 0.0722 | 0.3282 | 0.261 | 0.441 | 0.154 |
| `xgboost` | 0.2868 | 0.7502 | 0.0720 | 0.3250 | 0.299 | 0.356 | 0.192 |

## Final Test Classification Report

- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[5863, 732], [539, 393]]`

```text
precision    recall  f1-score   support

    captured     0.9158    0.8890    0.9022      6595
      failed     0.3493    0.4217    0.3821       932

    accuracy                         0.8311      7527
   macro avg     0.6326    0.6553    0.6422      7527
weighted avg     0.8457    0.8311    0.8378      7527
```
