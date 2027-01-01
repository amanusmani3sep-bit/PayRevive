# PayRevive — ML Dataset Design & Data Dictionary

**Version:** `1.0.0` (Design Phase — No dataset generated yet)  
**Purpose:** Define a single, consistent dataset structure usable with **Pandas**, **Scikit-learn**, and **XGBoost**, plus a realistic synthetic data generation blueprint and proper splitting strategy.

---

## 1. Flat Dataset Structure

For ML training and experimentation, data will be exported/generated as a single tabular dataset (one row per payment attempt):

- **Format:** `.csv` for human inspection (small samples) and `.parquet` for fast typed loading in Pandas.
- **Granularity:** 1 row = 1 payment attempt (`payment_id` is unique).
- **Recommended MVP synthetic size (next step):** `50,000` payment attempts spanning `~90` simulated days across `~5,000` customers (enough to train XGBoost, evaluate time-based splits, and simulate Thompson Sampling without bloating Git or slowing laptops).

---

## 2. Complete Data Dictionary

| # | Column Name | Stage | Role | Pandas Dtype | Allowed Values / Notes | Missing? |
| :-: | :--- | :---: | :--- | :--- | :--- | :---: |
| 1 | `payment_id` | T0 | ID (Drop for ML) | `string` | Unique attempt ID (`pay_000001`) | No |
| 2 | `order_id` | T0 | ID (Drop for ML) | `string` | Groups retries (`ord_000001`) | No |
| 3 | `customer_id` | T0 | ID (Group only) | `string` | Customer key (`cust_0001`) | No |
| 4 | `attempted_at` | T0 | Timestamp (Split) | `datetime64[ns, UTC]` | Attempt initiation time (UTC) | No |
| 5 | `amount_inr` | T0 | Numerical Feature | `float64` | `> 0.0` (log-skewed realistic amounts) | No |
| 6 | `currency` | T0 | Categorical Feature | `category` | `INR`, `USD` | No |
| 7 | `payment_method` | T0 | Categorical Feature | `category` | `card`, `upi`, `netbanking`, `wallet` | No |
| 8 | `card_network` | T0 | Categorical Feature | `category` | `visa`, `mastercard`, `rupay`, `amex`, `other` | Yes (non-card) |
| 9 | `card_type` | T0 | Categorical Feature | `category` | `credit`, `debit`, `prepaid` | Yes (non-card) |
| 10 | `issuer_bank` | T0 | Categorical Feature | `category` | `HDFC`, `ICICI`, `SBI`, `AXIS`, `KOTAK`, `OTHER` | Yes (~5%) |
| 11 | `is_international` | T0 | Boolean Feature | `bool` (`int8` in ML) | `true`/`false` in API; `0`/`1` in ML pipeline | No |
| 12 | `is_recurring` | T0 | Boolean Feature | `bool` (`int8` in ML) | `true`/`false` in API; `0`/`1` in ML pipeline | No |
| 13 | `attempt_number` | T0 | Numerical Feature | `int16` | `1, 2, 3, ...` | No |
| 14 | `order_hour` | T0 | Numerical Feature | `int8` | `0`–`23` (IST, derived from `attempted_at`) | No |
| 15 | `order_day_of_week` | T0 | Numerical Feature | `int8` | `0`–`6` (`0` = Mon, derived from `attempted_at`) | No |
| 16 | `is_weekend` | T0 | Boolean Feature | `bool` (`int8` in ML) | `true`/`false` in API; `0`/`1` in ML pipeline | No |
| 17 | `device_type` | T0 | Categorical Feature | `category` | `mobile`, `desktop`, `tablet` (`null` if missing) | Yes (~3%) |
| 18 | `customer_tenure_days` | T0 | Numerical Feature | `int32` | `>= 0` | No |
| 19 | `customer_past_attempts_30d` | T0 | Numerical Feature | `int32` | `>= 0` | No |
| 20 | `customer_past_fail_rate_30d` | T0 | Numerical Feature | `float32` | `0.0`–`1.0` | Yes (new users) |
| 21 | `merchant_method_fail_rate_24h` | T0 | Numerical Feature | `float32` | `0.0`–`1.0` | Yes (cold start) |
| 22 | `issuer_fail_rate_1h` | T0 | Numerical Feature | `float32` | `0.0`–`1.0` | Yes (cold start) |
| 23 | `gateway_status` | T1 | Outcome (No T0) | `category` | `captured`, `failed` | No |
| 24 | `payment_failed` | T1 | **Target (Model 1)** | `int8` | `0` = success, `1` = failed | No |
| 25 | `error_code` | T1 | Diagnosis Input | `category` | Razorpay-style code (e.g. `BAD_REQUEST_ERROR`) | Yes (if success) |
| 26 | `error_source` | T1 | Diagnosis Input | `category` | `bank`, `gateway`, `customer`, `business`, `internal` | Yes (if success) |
| 27 | `error_step` | T1 | Diagnosis Input | `category` | `payment_initiation`, `payment_authentication`, `payment_authorization`, `payment_capture` | Yes (if success) |
| 28 | `error_reason` | T1 | Diagnosis Input | `category` | e.g., `insufficient_funds`, `payment_timed_out`, `authentication_failed` | Yes (if success) |
| 29 | `error_description` | T1 | Raw Text / Debug | `string` | Human-readable gateway error message | Yes (if success) |
| 30 | `gateway_latency_ms` | T1 | Diagnosis Input | `int32` | `>= 50` ms | Yes (~2%) |
| 31 | `failure_category` | T1 | **Target (Model 2)** | `category` | Standardized 8 categories (see `ml_schema.md`) | Yes (if success) |
| 32 | `recovery_strategy` | T2 | Action (Bandit) | `category` | 7 recovery actions (see `ml_schema.md`) | Yes (if success) |
| 33 | `action_taken_at` | T2 | Timestamp | `datetime64[ns, UTC]` | Time recovery action started | Yes (if success) |
| 34 | `action_cost_inr` | T2 | Numerical (Reward) | `float32` | `>= 0.0` | Yes (if success) |
| 35 | `recovered` | T2 | **Reward (Bandit)** | `int8` | `0` = no, `1` = yes | Yes (if success) |
| 36 | `recovered_amount_inr` | T2 | Numerical (Reward) | `float64` | `0.0` or `amount_inr` | Yes (if success) |
| 37 | `time_to_recovery_sec` | T2 | Numerical (Metric) | `Int32` (nullable int) | `>= 0` seconds | Yes (if not recovered) |

> **Derived evaluation column (not stored in DB):** `net_reward_inr = recovered_amount_inr - action_cost_inr` is computed in Python during bandit evaluation.

---

## 3. Feature Preprocessing Plan (Scikit-learn & XGBoost)

To keep training reproducible and leak-free, wrap all preprocessing inside a Scikit-learn `Pipeline` + `ColumnTransformer` fit **only on the training split**:

| Feature Type | Columns | Scikit-learn / XGBoost Handling |
| :--- | :--- | :--- |
| **Numerical** | `amount_inr`, `attempt_number`, `order_hour`, `order_day_of_week`, `customer_tenure_days`, `customer_past_attempts_30d`, `customer_past_fail_rate_30d`, `merchant_method_fail_rate_24h`, `issuer_fail_rate_1h` | `SimpleImputer(strategy="median")` + `add_indicator=True` (for rate nulls). Scale with `StandardScaler` for Logistic Regression; no scaling needed for tree models (XGBoost/RandomForest). Optional `np.log1p(amount_inr)` for linear baselines. |
| **Categorical** | `currency`, `payment_method`, `card_network`, `card_type`, `issuer_bank`, `device_type` | `SimpleImputer(strategy="constant", fill_value="missing")` + `OneHotEncoder(handle_unknown="ignore")`. XGBoost can also use native categorical support (`enable_categorical=True`). |
| **Boolean** | `is_international`, `is_recurring`, `is_weekend` | Passed through as `0`/`1` integers. |
| **Diagnosis Text (optional later)** | `error_description` | Not required for MVP since `error_code`/`error_source`/`error_step`/`error_reason` carry the main signal. Can add TF-IDF later if needed. |

---

## 4. Missing Values Strategy

Real payment data always has missing values. Synthetic generation should include realistic missingness rather than a spotless table:

- **Structural nulls (Expected by design):**
  - `card_network` and `card_type` are `null` for `upi`, `netbanking`, and `wallet`.
  - All `T1` error fields and `T2` recovery fields are `null` when `payment_failed == 0`.
  - `time_to_recovery_sec` is `null` when `recovered == 0`.
- **Realistic operational nulls:**
  - `customer_past_fail_rate_30d` is `null` when `customer_past_attempts_30d == 0` (new customers). Do **not** blindly fill with `0.0` without a missingness indicator — new customers behave differently from customers with 0 failures across 20 attempts.
  - `issuer_bank` missing ~5% of the time (unknown BIN/PSP).
  - `device_type` missing ~3% of the time (server-to-server recurring charges or masked user-agent).
  - `gateway_latency_ms` missing ~2% of the time (client-dropped requests).

---

## 5. Class Imbalance Considerations

### 5.1 Failure Prediction (`payment_failed`)
- Real-world payment failure rates typically fall between **8% and 15%** (let's target ~**12%** overall in synthetic data).
- **Why raw Accuracy is misleading:** Predicting "always succeeds" achieves 88% accuracy while catching **0%** of failures.
- **What to use instead:**
  - **Metrics:** PR-AUC (Average Precision), ROC-AUC, Recall, Precision, F1-score, and Brier Score (probability calibration).
  - **Training:** `class_weight="balanced"` (Scikit-learn) or `scale_pos_weight = n_negative / n_positive` (XGBoost).
  - **Decision threshold:** Tune the probability threshold on the validation set to balance false alarms vs. missed failures.

### 5.2 Failure Diagnosis (`failure_category`)
- Multi-class imbalance exists here too (e.g., `insufficient_funds` and `network_timeout` are common; `risk_or_fraud_block` is rare ~3–5%).
- Use **Macro-F1**, **Weighted-F1**, and a per-class **Confusion Matrix**.

---

## 6. Realistic Synthetic Data Generation Blueprint

> **No purely random `np.random.choice()` labels!** If labels are independent of features, no ML model can learn anything meaningful.

Generate data in **5 realistic steps**:

1. **Simulate Customer & Order Population:**
   - Assign each customer a latent reliability profile (e.g., reliable, occasional low balance, high retry user) and signup date.
   - Sample `amount_inr` from a **log-normal distribution** (most orders ₹200–₹3,000, tail up to ₹50,000+).
   - Simulate realistic payment method mix for India (e.g., UPI ~50%, Card ~30%, Netbanking ~12%, Wallet ~8%).
2. **Simulate Temporal Effects & Outage Windows:**
   - Higher traffic during evenings (18:00–23:00 IST) and weekends.
   - Inject short, realistic **bank/PSP outage windows** (e.g., 2–4 hours where `SBI` or `HDFC` UPI failure rates jump from ~8% to ~35–50%).
   - Slightly higher `insufficient_funds` rates in the last week of the month (pre-salary).
3. **Compute Pre-Payment Rolling Features Strictly Chronologically:**
   - Sort attempts by `attempted_at` and compute `customer_past_attempts_30d`, `customer_past_fail_rate_30d`, `merchant_method_fail_rate_24h`, and `issuer_fail_rate_1h` using **only completed past rows** (`timestamp < attempted_at`, excluding pending/in-flight attempts).
4. **Generate Failure Probability & Failure Reason via Causal Rules + Noise:**
   - Base log-odds adjusted by: `payment_method`, `amount_inr`, `is_international`, `is_recurring`, `attempt_number`, customer latent reliability, active bank outage window, and hour of day.
   - Draw `payment_failed ~ Bernoulli(p)`.
   - If `payment_failed == 1`, sample `failure_category` conditioned on context (e.g., outage window → `issuer_downtime`; high amount + debit/wallet → `limit_exceeded`; recurring renewal + end of month → `insufficient_funds`), then map to realistic Razorpay-like `error_code`, `error_source`, `error_step`, `error_reason`, and `gateway_latency_ms`.
5. **Simulate Recovery Strategies & True Uplift:**
   - Assign each failure an action (with some exploration randomness so the dataset supports offline evaluation).
   - Model realistic action-specific recovery probabilities conditioned on `failure_category` (e.g., `delayed_retry_30m` excels on `issuer_downtime`; `delayed_retry_24h` excels on `insufficient_funds`; `payment_link_whatsapp` excels on `authentication_failed`; `no_action_manual_review` on `risk_or_fraud_block`).
   - Compute `recovered`, `recovered_amount_inr`, `action_cost_inr`, and `time_to_recovery_sec`.

---

## 7. Train / Validation / Test Split Strategy

### 7.1 Payment Failure Prediction (Chronological Time Split)
Random splitting leaks future outage windows and rolling statistics into the training set. Use a **strict time-based split** ordered by `attempted_at`:

| Split | Time Window (90-day example) | Approximate Share | Purpose |
| :--- | :--- | :---: | :--- |
| **Train** | Days 1 – 63 | ~70% | Fit preprocessing pipelines and model parameters |
| **Validation** | Days 64 – 76 | ~15% | Hyperparameter tuning, early stopping, probability threshold tuning |
| **Test** | Days 77 – 90 | ~15% | Final unbiased evaluation (touch **once** before reporting) |

### 7.2 Additional Safeguards
- **Order-level integrity:** Do not split retries of the same `order_id` across train and test.
- **No future leakage in scalers/imputers:** Always `.fit()` only on **Train**, then `.transform()` Validation and Test.
- **Cross-validation:** If running CV on the training set, use `TimeSeriesSplit` instead of shuffled `KFold`.
- **Failure Diagnosis:** Apply the same chronological split filtered to rows where `payment_failed == 1` (verify rare classes like `risk_or_fraud_block` appear in all splits).
- **Recovery Bandit:** Evaluate sequentially by replaying failed attempts in chronological order so the bandit updates its beliefs online, just as it would in production.
