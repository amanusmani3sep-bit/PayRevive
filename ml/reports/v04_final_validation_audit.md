# PayRevive — v0.4 Final Validation Audit Report

**Scope:** Read-only audit of `ml/data/v04/` (`77,151` rows × `40` cols) and saved model `ml/models/v04/failure_prediction_pipeline.joblib` (`xgb-v0.4.0`).  
**Reliability Plot:** `ml/reports/v04/calibration_curve.png`  
**Note:** All results are on **synthetic data** — they do not claim real-world payment performance. No models were retrained, and no datasets, source files, or Git history were modified.

---

## Overall Verdicts

| Audit Area | Verdict | Summary |
| :--- | :---: | :--- |
| **1. Dataset Quality** | **PASS** | `0` validation errors, `0` impossible cross-method errors, `0` invalid-instrument retries, balanced `90d/30d/30d` seasonality, steady cold-start (`~4.9%`). |
| **2. Leakage Safety** | **PASS** | `0` overlap between `21` raw T0 features + `19` engineered features and `BANNED_FOR_T0`; `0` rolling-stat mismatches under strict `ts_prev < ts_ns`. |
| **3. Calibration** | **PASS** | Exceptional probability calibration (`Test Brier = 0.0842`, `BSS = +0.0993`, `slope = 0.9825`, `intercept = -0.0211`, `ECE = 0.0038`). |
| **4. Model Generalization** | **PASS** | `xgb-v0.4.0` selected strictly on validation PR-AUC (`0.2849`); untouched test confirms generalization (`PR-AUC = 0.3016`, `2.89×` random, `ROC-AUC = 0.7320`, stable val→test recall). |
| **5. Segment Stability** | **WARNING** | All major rails, calendar windows, and amount tiers are rock-solid (`ROC-AUC 0.708–0.742`, positive BSS everywhere). **Caveat:** `new (<30d)` customers have **`0` rows in `test`** (fixed cohort signed up before sim start), and `international` has `n=461` (`<500`). |
| **6. SHAP Readiness** | **PASS** | Clean, well-calibrated `XGBClassifier` inside a deterministic sklearn `Pipeline` with no leakage and stable probabilities — ready for `TreeExplainer` SHAP. |

---

## 1. Calibration Audit (`xgb-v0.4.0`)

| Split | Prevalence | Mean Pred `p` | Brier Score | Ref Brier (Prev) | **Brier Skill Score (BSS)** | Slope | Intercept | ECE (10 q-bins) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** | `0.1019` | `0.1046` | `0.0829` | `0.0915` | **`+0.0937`** | `0.9785` | `-0.0743` | `0.0063` |
| **Test** | `0.1044` | `0.1034` | **`0.0842`** | `0.0935` | **`+0.0993`** | **`0.9825`** | **`-0.0211`** | **`0.0038`** |

- **Reliability bin alignment (Test, 10 quantile bins):**
  - Predicted: `[0.029, 0.037, 0.044, 0.053, 0.063, 0.077, 0.096, 0.124, 0.172, 0.339]`
  - Observed: `[0.023, 0.039, 0.043, 0.066, 0.063, 0.085, 0.096, 0.119, 0.172, 0.339]`
- **Verdict:** Yes — **`Brier = 0.0842` represents genuinely useful calibration**, beating the prevalence-only baseline by **`+9.93%` (`BSS = +0.0993`)** with slope nearly `1.00` (`0.9825`) and tiny `ECE = 0.0038`.

---

## 2. Leakage Audit

- **Raw T0 features (`21`):** Zero overlap with `BANNED_FOR_T0` (IDs, timestamps, T1 gateway/error/target cols, T2 recovery cols).
- **Engineered features (`19` inside `T0FeatureEngineer`):**
  - Numeric (`8`): `amount_log1p`, `amount_to_method_median` *(medians fit on `train` only)*, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `issuer_minus_method_fail_rate`, `expected_past_failures_30d`.
  - Flags (`11`): `is_high_value_upi`, `is_high_value_wallet`, `is_evening_peak`, `is_late_night`, `is_new_customer`, `is_retry`, `card_mobile_flag`, `netbanking_weekend_flag`, `intl_high_amt_flag`, `new_cust_high_amt_flag`, `recurring_risk_flag`.
- **Calendar features (`day_of_month`, `is_month_end`, `days_until_month_end`):** Deterministically derived from `attempted_at` (IST) — known before payment submission, zero future info.
- **Rolling statistics:** Independently verified with `0` mismatches across `customer_past_attempts_30d` / `customer_past_fail_rate_30d` (`61,841` rows), `merchant_method_fail_rate_24h` (`76,628` rows), and `issuer_fail_rate_1h` (`72,818` rows) under strict `ts_prev < ts_ns`.

---

## 3. Model Selection Audit

- Verified `train_failure_v04.py` selects model & threshold **strictly using validation data** (`max` val PR-AUC, `best_f1` threshold from val PR curve).
- Recomputed metrics match `failure_prediction_metadata.json` identically:
  - `val PR-AUC`: saved `0.284905` == recomputed `0.284905` → `xgboost` is indeed the highest among all 4 candidates (`lr=0.2826`, `hgb=0.2787`, `rf=0.2563`).
  - `selected_threshold`: saved `0.169306` == val `best_f1` threshold `0.169306`.
  - `test PR-AUC`: saved `0.301559` == recomputed `0.301559`.
  - `test ROC-AUC`: saved `0.731983` == recomputed `0.731983`.
  - `test Brier`: saved `0.084216` == recomputed `0.084216`.

---

## 4. Segment Stability (Untouched Test Set, `n = 15,296`)

| Segment | `n` | Failed | Fail % | PR-AUC | Lift | ROC-AUC | Brier | BSS | Sample Flag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Month-end (`day>=25`) | `2,914` | `404` | `13.86%` | `0.3604` | `2.60×` | `0.7417` | `0.1055` | `+0.1167` | OK |
| Normal days (`day<25`) | `12,382` | `1,193` | `9.63%` | `0.2806` | `2.91×` | `0.7243` | `0.0792` | `+0.0902` | OK |
| Method: `upi` | `7,665` | `717` | `9.35%` | `0.2686` | `2.87×` | `0.7189` | `0.0776` | `+0.0852` | OK |
| Method: `card` | `4,673` | `554` | `11.86%` | `0.3294` | `2.78×` | `0.7391` | `0.0932` | `+0.1084` | OK |
| Method: `netbanking` | `1,772` | `250` | `14.11%` | `0.3596` | `2.55×` | `0.7199` | `0.1084` | `+0.1057` | OK |
| Method: `wallet` | `1,186` | `76` | `6.41%` | `0.2163` | `3.37×` | `0.7289` | `0.0558` | `+0.0700` | OK |
| Customer: `new (<30d)` | **`0`** | `0` | N/A | N/A | N/A | N/A | N/A | N/A | **SMALL (0 rows)** |
| Customer: `existing (>=30d)` | `15,296` | `1,597` | `10.44%` | `0.3016` | `2.89×` | `0.7320` | `0.0842` | `+0.0993` | OK |
| Domestic (`is_intl=False`) | `14,835` | `1,490` | `10.04%` | `0.2871` | `2.86×` | `0.7269` | `0.0820` | `+0.0922` | OK |
| International (`is_intl=True`) | `461` | `107` | `23.21%` | `0.4790` | `2.06×` | `0.7181` | `0.1549` | `+0.1307` | **SMALL (`n<500`)** |
| Amount: low (`<= ₹1,000`) | `6,653` | `633` | `9.51%` | `0.2974` | `3.13×` | `0.7302` | `0.0773` | `+0.1019` | OK |
| Amount: medium (`₹1k–5k`) | `6,706` | `626` | `9.33%` | `0.2549` | `2.73×` | `0.7190` | `0.0781` | `+0.0772` | OK |
| Amount: high (`> ₹5,000`) | `1,937` | `338` | `17.45%` | `0.3875` | `2.22×` | `0.7076` | `0.1291` | `+0.1038` | OK |

*(Note: `new (<30d)` customers disappear in `test` because the generator creates a fixed pool of `5,000` customers prior to the 30-day warm-up + 120-day train/val period. Mention this honestly as a synthetic limitation rather than hiding it.)*

---

## Recommendation

**YES — Freeze `v0.4` (`xgb-v0.4.0`) now** and proceed immediately to **SHAP Explainability**, **T1 Failure Diagnosis**, and **T2 Thompson Sampling** to complete the PayRevive AI/ML showcase today. Document the `new (<30d)` cohort limitation honestly in the final portfolio README.
