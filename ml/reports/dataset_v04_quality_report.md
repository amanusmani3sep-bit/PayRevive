# PayRevive — Synthetic Dataset v0.4 Quality Report

**Status:** PASSED (0 errors)  
**Rows:** `77,151` | **Columns:** `40` (`37` v0.3 + `3` T0 calendar features)  
**Overall Failure Rate:** `10.85%`  
**Date Range (post 30d burn-in):** `2026-09-01 00:00:00+00:00` → `2027-01-28 23:17:31+00:00`

## Split Summary (90d / 30d / 30d Chronological, Order-Grouped)

| Split | Rows | Failure Rate | Month-End Share | Zero-History (`past_30d=0`) | `issuer_1h` Null |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `train` | 46,463 | 11.20% | 20.4% | 4.85% | 18.1% |
| `val` | 15,392 | 10.19% | 20.5% | 4.75% | 18.0% |
| `test` | 15,296 | 10.44% | 19.1% | 4.98% | 17.9% |

## v0.3 → v0.4 Audit Fixes Verified

| Audit Dimension | v0.3 | **v0.4** |
| :--- | :---: | :---: |
| Month-end visible to T0? | No (hidden) | **Yes** (`day_of_month`, `is_month_end`, `days_until_month_end`) |
| Month-end rows in `val` / `test` | `0.0%` / `37.3%` | **`20.5%` / `19.1%`** |
| Cold-start `past_attempts_30d` PSI (`tr→va` / `tr→te`) | `0.2481` / `0.2842` | **`0.0003` / `0.0002`** |
| `merchant_method_fail_rate_24h` PSI (`tr→va` / `tr→te`) | `0.2469` / `0.0853` | **`0.0996` / `0.0596`** |
| Impossible cross-method `error_reason` | `1,298` (`23.41%`) | **`0` (`0.00%`)** |
| Shared/ambiguous `error_reason` (non-1-to-1) | `0 / 16` | **`5 / 21`** |
| Retries `< 60s` | `135` (`min 0s`) | **`0` (`min 120s`, med `3612s`)** |
| Retries after `invalid_instrument` | `137` | **`0`** |
| Amount `> ₹10,000` share | `0.76%` | **`6.56%`** (`> ₹15k`: `3.34%`) |
| `issuer_fail_rate_1h` null % | `25.60%` | **`18.03%`** |

## Month-End Effect
- Month-end (`day >= 25`) failure rate: **`15.64%`**
- Non-month-end failure rate: **`9.64%`**

## Independent Rolling History, Timezone & Boundary Checks
- **Strict `ts_prev < ts_ns` rolling verification (`0` mismatches):**
  - `customer_past_attempts_30d`: `0 / 61,841` mismatches (post-Day-30 window)
  - `customer_past_fail_rate_30d`: `0 / 61,841` mismatches
  - `merchant_method_fail_rate_24h`: `0 / 76,628` mismatches (post-Day-1 window)
  - `issuer_fail_rate_1h`: `0 / 72,818` mismatches (post-Day-1 window)
- **IST outage alignment:** `84.94%` of high-issuer-failure rows (`issuer_fail_rate_1h > 0.35`) occur in `10:00–23:00 IST` (`4.00%` in `00:00–05:00 IST`).
- **Weekend weighting:** `is_weekend = 32.63%` (matches `1.25×` weighting ≈ `33.3%`).
- **Order-grouped split boundaries:** `0 / 0 / 0` `order_id` overlaps. `4` boundary retries on Sep 1 (`02:18–07:40 UTC`) had their attempt 1 on Aug 31 (discarded 30-day warm-up period).

## Key Missingness Summary (`77,151` rows)
- `card_network` / `card_type`: `69.81%` (structural non-card)
- `issuer_bank`: `4.97%` (operational)
- `device_type`: `2.91%` (operational)
- `customer_past_fail_rate_30d`: `4.86%` (steady across splits after 30-day burn-in)
- `merchant_method_fail_rate_24h`: `0.00%`
- `issuer_fail_rate_1h`: `18.03%` (down from `25.60%` in v0.3)
- `gateway_latency_ms`: `1.13%`

## Fair ML Comparison (`v0.3` vs `v0.4` — Non-Identical Benchmarks)

> **Important:** `v0.3` and `v0.4` are **different datasets** (`50k` / 90d vs `77k` / 150d post burn-in), so this is **not** a row-for-row apples-to-apples comparison. Compare **lift over random PR-AUC** (`PR-AUC / fail_rate`) and **Brier calibration**.

### v0.4 Validation Model Comparison (`21` raw T0 features + `T0FeatureEngineer`)

| Model | Val PR-AUC | Val ROC-AUC | Val Brier | Val F1 | Precision | Recall | Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`xgboost`** *(selected)* | **0.2849** | **0.7370** | **0.0829** | 0.3338 | 0.279 | 0.415 | 0.169 |
| `logistic_regression` | 0.2826 | 0.7329 | 0.1940 | **0.3355** | 0.310 | 0.366 | 0.658 |
| `hist_gradient_boosting` | 0.2787 | 0.7337 | 0.0833 | 0.3275 | 0.271 | 0.415 | 0.165 |
| `random_forest` | 0.2563 | 0.7197 | 0.1412 | 0.3097 | 0.239 | 0.439 | 0.438 |

### Final Test Set Metrics Comparison

| Metric | `v0.3` (`lr-v0.3.0`, non-identical) | **`v0.4` (`xgb-v0.4.0`, new benchmark)** |
| :--- | :---: | :---: |
| Test Failure Rate (random PR baseline) | `12.38%` (`0.1238`) | **`10.44%` (`0.1044`)** |
| **Test PR-AUC** | `0.3543` | **`0.3016`** |
| **Lift over Random PR Baseline** | `2.86×` | **`2.89×`** |
| **Test ROC-AUC** | `0.7517` | **`0.7320`** |
| **Test Brier Score** *(lower better)* | `0.2054` | **`0.0842`** |
| Test Precision (`best_f1` thr) | `0.3493` | `0.2857` |
| Test Recall (`best_f1` thr) | `0.4217` | `0.4108` |
| Test F1 (`best_f1` thr) | `0.3821` | `0.3370` |
| High-Recall Operating Point (val thr) | `R=0.7264`, `P=0.2283` (`thr=0.461` vs val `0.650`) | **`R=0.6331`, `P=0.1995`** (`thr=0.100` vs val `0.650`) |

> Notice how cleanly `v0.4` eliminated the `val → test` recall jump (`0.650 → 0.6331` vs v0.3's `0.650 → 0.7264`) and delivered far better probability calibration (`Brier = 0.0842` vs `0.2054`) while maintaining the same **~2.89×** lift over random baseline.

## v0.3 Preservation (SHA-256 Checksums)
All 6 v0.3 baseline files recorded in `ml/reports/v03_baseline_checksums.json` were verified **100% unchanged** after v0.4 generation and training.

## Errors
None — all validation checks passed.
