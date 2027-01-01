# PayRevive — SHAP Explainability Analysis (`xgb-v0.4.0`)

> **Important:** All explanations are computed on the **frozen `xgb-v0.4.0` model** and **synthetic v0.4 test data**. SHAP explains *model associations in log-odds space* — it does **not** prove real-world causation.

## Methodology & Verification
- **Explainer:** `shap.TreeExplainer` applied directly to the frozen `XGBClassifier` (`64` transformed features from `prep`).
- **Target explained:** Class `1` (`payment_failed = 1`) in raw log-odds margin space.
- **Global sample:** `2,000` deterministic rows from untouched `ml/data/v04/test.parquet` (`seed=42`).
- **Base value (expected log-odds):** `-2.0780` (≈ `11.13%` baseline odds).
- **Additivity check (`base + Σ SHAP == raw margin`):** **`max_abs_err = 4.24e-06`** (PASS).
- **Probability match (`sigmoid(base + Σ SHAP) == pipeline.predict_proba`):** **`max_abs_err = 3.76e-07`** (PASS).

## Top 10 Global Features (Mean |SHAP|)

| Rank | Feature | Mean \|SHAP\| (log-odds) |
| :-: | :--- | :---: |
| 1 | `customer_past_fail_rate_30d` | `0.22879` |
| 2 | `issuer_fail_rate_1h` | `0.21263` |
| 3 | `issuer_bank_SBI` | `0.11184` |
| 4 | `merchant_method_fail_rate_24h` | `0.10101` |
| 5 | `is_recurring` | `0.10013` |
| 6 | `amount_inr` | `0.09395` |
| 7 | `expected_past_failures_30d` | `0.08956` |
| 8 | `customer_tenure_days` | `0.08935` |
| 9 | `days_until_month_end` | `0.08220` |
| 10 | `hour_cos` | `0.07318` |

## Generated Plots (`ml/reports/shap/`)
- `global_shap_bar.png`
- `global_shap_beeswarm.png`
- `dependence_1_customer_past_fail_rate_30d.png`
- `dependence_2_issuer_fail_rate_1h.png`
- `dependence_3_issuer_bank_SBI.png`
- `dependence_4_merchant_method_fail_rate_24h.png`
- `dependence_5_is_recurring.png`
- `waterfall_high_risk.png`
- `waterfall_low_risk.png`
- `waterfall_true_positive_failed.png`
- `waterfall_true_negative_captured.png`
- `force_high_risk.html`
- `force_low_risk.html`
- `force_true_positive_failed.html`
- `force_true_negative_captured.html`

## Four Representative Test Case Explanations

### `high_risk` (`pay_063225`)
- Predicted failure probability is **87.2%** (actual=`1`). Main upward risk drivers: `attempt_number` (value=3) increases failure log-odds by +0.925, `customer_past_fail_rate_30d` (value=0.6) increases failure log-odds by +0.733, `is_international` (value=1) increases failure log-odds by +0.583. Main protective drivers: `day_of_month` (value=1) reduces failure log-odds by -0.082, `customer_tenure_days` (value=419) reduces failure log-odds by -0.081, `days_until_month_end` (value=30) reduces failure log-odds by -0.066.
- **Base log-odds:** `-2.0780` | **Σ SHAP:** `+4.0007`
- **Top 5 Positive Risk Contributors (push toward failure):** `attempt_number`=3 (`+0.925`), `customer_past_fail_rate_30d`=0.6 (`+0.733`), `is_international`=1 (`+0.583`), `amount_inr`=2.28e+04 (`+0.489`), `expected_past_failures_30d`=3 (`+0.363`)
- **Top 5 Negative Risk Contributors (push toward success):** `day_of_month`=1 (`-0.082`), `customer_tenure_days`=419 (`-0.081`), `days_until_month_end`=30 (`-0.066`), `customer_past_attempts_30d`=5 (`-0.064`), `issuer_bank_SBI`=0 (`-0.064`)

### `low_risk` (`pay_072720`)
- Predicted failure probability is **1.7%** (actual=`0`). Main upward risk drivers: `issuer_bank_ICICI` (value=0) increases failure log-odds by +0.011, `card_type_credit` (value=0) increases failure log-odds by +0.010, `card_network_mastercard` (value=0) increases failure log-odds by +0.005. Main protective drivers: `payment_method_wallet` (value=1) reduces failure log-odds by -0.276, `merchant_method_fail_rate_24h` (value=0) reduces failure log-odds by -0.203, `customer_past_fail_rate_30d` (value=0) reduces failure log-odds by -0.186.
- **Base log-odds:** `-2.0780` | **Σ SHAP:** `-2.0031`
- **Top 5 Positive Risk Contributors (push toward failure):** `issuer_bank_ICICI`=0 (`+0.011`), `card_type_credit`=0 (`+0.010`), `card_network_mastercard`=0 (`+0.005`), `issuer_bank_KOTAK`=0 (`+0.003`), `card_network_missing`=1 (`+0.002`)
- **Top 5 Negative Risk Contributors (push toward success):** `payment_method_wallet`=1 (`-0.276`), `merchant_method_fail_rate_24h`=0 (`-0.203`), `customer_past_fail_rate_30d`=0 (`-0.186`), `customer_tenure_days`=675 (`-0.152`), `issuer_fail_rate_1h`=0 (`-0.142`)

### `true_positive_failed` (`pay_075935`)
- Predicted failure probability is **42.4%** (actual=`1`). Main upward risk drivers: `is_recurring` (value=1) increases failure log-odds by +0.515, `amount_inr` (value=1.59e+04) increases failure log-odds by +0.453, `customer_past_fail_rate_30d` (value=0.333) increases failure log-odds by +0.319. Main protective drivers: `customer_tenure_days` (value=899) reduces failure log-odds by -0.166, `issuer_fail_rate_1h` (value=0) reduces failure log-odds by -0.139, `hour_cos` (value=-0.707) reduces failure log-odds by -0.054.
- **Base log-odds:** `-2.0780` | **Σ SHAP:** `+1.7729`
- **Top 5 Positive Risk Contributors (push toward failure):** `is_recurring`=1 (`+0.515`), `amount_inr`=1.59e+04 (`+0.453`), `customer_past_fail_rate_30d`=0.333 (`+0.319`), `amount_to_method_median`=13.6 (`+0.272`), `issuer_bank_OTHER`=1 (`+0.219`)
- **Top 5 Negative Risk Contributors (push toward success):** `customer_tenure_days`=899 (`-0.166`), `issuer_fail_rate_1h`=0 (`-0.139`), `hour_cos`=-0.707 (`-0.054`), `attempt_number`=1 (`-0.051`), `card_network_visa`=1 (`-0.048`)

### `true_negative_captured` (`pay_069006`)
- Predicted failure probability is **4.1%** (actual=`0`). Main upward risk drivers: `payment_method_netbanking` (value=1) increases failure log-odds by +0.249, `device_type_missing` (value=1) increases failure log-odds by +0.105, `issuer_bank_HDFC` (value=0) increases failure log-odds by +0.022. Main protective drivers: `customer_past_fail_rate_30d` (value=0) reduces failure log-odds by -0.190, `issuer_fail_rate_1h` (value=0) reduces failure log-odds by -0.149, `merchant_method_fail_rate_24h` (value=0.0667) reduces failure log-odds by -0.122.
- **Base log-odds:** `-2.0780` | **Σ SHAP:** `-1.0734`
- **Top 5 Positive Risk Contributors (push toward failure):** `payment_method_netbanking`=1 (`+0.249`), `device_type_missing`=1 (`+0.105`), `issuer_bank_HDFC`=0 (`+0.022`), `payment_method_wallet`=0 (`+0.018`), `issuer_bank_ICICI`=0 (`+0.014`)
- **Top 5 Negative Risk Contributors (push toward success):** `customer_past_fail_rate_30d`=0 (`-0.190`), `issuer_fail_rate_1h`=0 (`-0.149`), `merchant_method_fail_rate_24h`=0.0667 (`-0.122`), `amount_inr`=1.63e+03 (`-0.090`), `issuer_bank_SBI`=0 (`-0.087`)

## Limitations
- **No causal claim:** SHAP attributes credit inside the fitted model; correlated features (e.g., `attempt_number` and `customer_past_fail_rate_30d`, or `order_day_of_week` and `is_weekend`) split credit across themselves.
- **Synthetic data caveat:** Patterns reflect the simulated generator (`v0.4`) and must be recomputed once real Razorpay logs are connected.
- **Cohort note:** As documented in `v04_final_validation_audit.md`, `new (<30d)` customers have `0` rows in `test.parquet`.
