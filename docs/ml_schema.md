# PayRevive — ML Data Schema & Backend Coordination Specification

**Version:** `1.0.0` (Design Phase — No models trained or DB tables created yet)  
**Owners:**
- **AI/ML & Recovery Intelligence:** Schema definition, feature engineering, model training, SHAP explainability, and recovery bandit policy.
- **Backend, Frontend, Database & Payments (Shivam):** PostgreSQL schema implementation, FastAPI endpoints, Next.js UI, and Razorpay Test Mode integration.

---

## 1. Data Lifecycle Overview

Every payment flows through three strictly separated time stages. Keeping these stages distinct guarantees **no data leakage** during model training and gives the backend a clean logging contract.

```mermaid
flowchart LR
    T0["Stage T0: Pre-Payment<br/>(Prediction Time)"] --> T1["Stage T1: Post-Payment<br/>(Gateway Outcome & Diagnosis)"]
    T1 --> T2["Stage T2: Recovery Loop<br/>(Decision & Reward Logging)"]
```

| Stage | When it happens | Primary ML Use |
| :--- | :--- | :--- |
| **T0 — Pre-Payment** | Just before calling Razorpay to charge the customer | Input features (`X`) for **Payment Failure Prediction** |
| **T1 — Post-Payment** | After Razorpay returns success or failure (via API/webhook) | Ground-truth target for Failure Prediction; inputs & target for **Failure Diagnosis** |
| **T2 — Recovery Loop** | After a failure occurs and PayRevive chooses a recovery action | Context, action, and reward logging for **Recovery Intelligence (Bandits)** |

---

## 2. Payment Failure Prediction

### 2.1 Prediction Objective
Predict the probability that a payment attempt will fail **before** it is submitted to the payment gateway:

$$P(\text{payment\_failed} = 1 \mid X_{T0})$$

This enables proactive actions (e.g., warning a customer about a flaky method, suggesting an alternate rail, or preparing a smarter recovery plan).

### 2.2 Target Variable

| Field | Type | Allowed Values | Description |
| :--- | :--- | :--- | :--- |
| `payment_failed` | `integer` (`int`) | `0` = succeeded, `1` = failed | Binary label derived from the final gateway status of that attempt (`captured` → `0`, `failed` → `1`). |

> **Labeling rule:** Exclude pending/unconfirmed payments (`created`, `authorized` without capture) from training until they reach a terminal state (`captured` or `failed`).

### 2.3 Pre-Payment Input Features (`T0`)

All features below are guaranteed to be known **before** sending the payment request to Razorpay.

| Feature Name | ML Type | Suggested PG / API Type | Allowed Values / Range | Required | Nullable | Description |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `amount_inr` | Numerical (float) | `NUMERIC(12, 2)` / `float` | `> 0.0` | Required | No | Transaction amount in INR (convert from Razorpay paise ÷ 100). |
| `currency` | Categorical | `VARCHAR(3)` / `str` | `INR`, `USD` (MVP: `INR`) | Required | No | ISO 4217 currency code. |
| `payment_method` | Categorical | `VARCHAR(20)` / `str` | `card`, `upi`, `netbanking`, `wallet` | Required | No | Selected payment rail. |
| `card_network` | Categorical | `VARCHAR(20)` / `str` | `visa`, `mastercard`, `rupay`, `amex`, `other`, `null` | Optional | Yes | Card network; `null` for non-card payments. |
| `card_type` | Categorical | `VARCHAR(16)` / `str` | `credit`, `debit`, `prepaid`, `null` | Optional | Yes | Card subtype; `null` for non-card payments. |
| `issuer_bank` | Categorical | `VARCHAR(64)` / `str` | e.g., `HDFC`, `ICICI`, `SBI`, `AXIS`, `KOTAK`, `OTHER` | Required | Yes | Issuing bank or UPI PSP handle bank (may be unknown pre-payment). |
| `is_international` | Boolean | `BOOLEAN` / `bool` | `true`, `false` (default `false` if unknown pre-BIN) | Required | No | Whether the payment instrument is issued outside India. |
| `is_recurring` | Boolean | `BOOLEAN` / `bool` | `true`, `false` | Required | No | `true` for subscription/auto-debit renewals; `false` for one-time checkout. |
| `attempt_number` | Numerical (int) | `SMALLINT` / `int` | `>= 1` | Required | No | Attempt count for the same order (`1` = first try, `2` = first retry, etc.). |
| `order_hour` | Numerical (int) | `SMALLINT` / `int` | `0`–`23` | Derived | No | Local hour of day (IST) derived from `attempted_at`. |
| `order_day_of_week` | Numerical (int) | `SMALLINT` / `int` | `0`–`6` (`0` = Monday) | Derived | No | Day of week derived from `attempted_at`. |
| `is_weekend` | Boolean | `BOOLEAN` / `bool` | `true`, `false` | Derived | No | Derived flag (`order_day_of_week >= 5`). |
| `device_type` | Categorical | `VARCHAR(16)` / `str` | `mobile`, `desktop`, `tablet`, `null` | Optional | Yes | Client device category from user-agent (`null` if unavailable). |
| `customer_tenure_days` | Numerical (int) | `INTEGER` / `int` | `>= 0` | Derived | No | Days since customer account creation at `attempted_at`. |
| `customer_past_attempts_30d` | Numerical (int) | `INTEGER` / `int` | `>= 0` | Derived | No | Completed payment attempts by this customer in the **strictly preceding** 30 days. |
| `customer_past_fail_rate_30d` | Numerical (float) | `NUMERIC(5, 4)` / `float` | `0.0`–`1.0` | Derived | Yes | Historical failure ratio in preceding 30 days; `null` if no prior attempts. |
| `merchant_method_fail_rate_24h` | Numerical (float) | `NUMERIC(5, 4)` / `float` | `0.0`–`1.0` | Optional (Derived) | Yes | Rolling 24h failure rate for this `payment_method` across the merchant (captures outages). |
| `issuer_fail_rate_1h` | Numerical (float) | `NUMERIC(5, 4)` / `float` | `0.0`–`1.0` | Optional (Derived) | Yes | Rolling 1h failure rate for `issuer_bank` (captures bank downtime spikes). |

> **Important:** All rolling/historical features (`*_30d`, `*_24h`, `*_1h`) **must** be computed strictly using **completed (terminal)** events with `timestamp < attempted_at` (never pending/in-flight attempts) so future outcomes never leak into past predictions.
> **Note on Derived columns:** Columns marked `Derived` are computed from `attempted_at`, customer signup date, or historical attempts — Shivam does **not** need to store them as separate columns in PostgreSQL unless desired for caching.

---

## 3. Failure Diagnosis

### 3.1 Objective
When a payment **fails** (`payment_failed == 1`), classify *why* it failed into a standardized, actionable category. This tells the recovery engine whether retrying makes sense and which recovery strategy fits best.

### 3.2 Target Variable: `failure_category`

Standardized multi-class target mapped from Razorpay error codes/reasons:

| Category Value | Type | Typical Causes / Razorpay Signals | Recoverable? |
| :--- | :--- | :--- | :--- |
| `insufficient_funds` | Soft decline | Low balance, credit limit exceeded | Yes (delayed retry / reminder) |
| `issuer_downtime` | Soft decline | Bank server timeout, PSP unavailable, maintenance | Yes (short retry / alternate method) |
| `network_timeout` | Soft decline | Gateway timeout, dropped connection, client disconnect | Yes (immediate/short retry) |
| `authentication_failed` | Soft decline | OTP failure, 3DS abandoned, UPI PIN failed/timeout | Yes (prompt customer / payment link) |
| `risk_or_fraud_block` | Hard decline | Suspected fraud, issuer risk block, velocity rule | No (escalate / do not auto-retry) |
| `invalid_instrument` | Hard decline | Expired card, invalid VPA, incorrect CVV/details | Only if customer updates method |
| `limit_exceeded` | Soft/Medium | Daily/per-txn UPI or card limit reached | Yes (next-day retry / alternate rail) |
| `other_unknown` | Unknown | Unmapped or missing gateway error code | Cautious fallback |

### 3.3 Feature Availability: Pre-Failure vs. Post-Failure

Failure Diagnosis runs **only after** a payment fails (`T1`), so it may legitimately use both `T0` and `T1` gateway diagnostic fields.

| Feature Group | Available Before Failure (`T0`)? | Available After Failure (`T1`)? | Examples |
| :--- | :---: | :---: | :--- |
| Pre-payment context | Yes | Yes | `amount_inr`, `payment_method`, `issuer_bank`, `attempt_number`, `order_hour`, `is_recurring` |
| Customer & rolling history | Yes | Yes | `customer_past_fail_rate_30d`, `issuer_fail_rate_1h`, `merchant_method_fail_rate_24h` |
| Gateway error metadata | **No** | Yes | `error_code`, `error_source`, `error_step`, `error_reason`, `error_description` |
| Processing latency | **No** | Yes | `gateway_latency_ms` (time from request to terminal response) |
| Terminal status signal | **No** | Yes | `gateway_status` (`failed`) |

> **Rule of thumb:** Never feed `error_code`, `error_source`, `error_step`, `error_reason`, `error_description`, or `gateway_latency_ms` into the **Payment Failure Prediction** model. Those are strictly post-payment (`T1`) signals.

---

## 4. Data Leakage Prevention

Data leakage happens when a model sees information during training that would not exist at real prediction time. It produces unrealistically high offline metrics that fail in production.

### 4.1 Hard Separation Rules

| Stage | Fields | Allowed in Failure Prediction (`T0`)? | Allowed in Failure Diagnosis (`T1`)? | Allowed in Recovery Engine (`T2`)? |
| :--- | :--- | :---: | :---: | :---: |
| **T0** | Pre-payment & strictly past rolling features | **YES** | **YES** | **YES** |
| **T1** | `payment_failed`, `gateway_status`, `error_code`, `error_source`, `error_step`, `error_reason`, `error_description`, `gateway_latency_ms`, `failure_category` | **NEVER** | YES (inputs except target `failure_category`) | **YES** (context for failed payments) |
| **T2** | `recovery_strategy`, `action_taken_at`, `action_cost_inr`, `recovered`, `recovered_amount_inr`, `net_reward_inr`, `time_to_recovery_sec` | **NEVER** | **NEVER** | Outcome/label fields only after action completes |

### 4.2 Explicitly Banned Features for Failure Prediction
1. `payment_id`, `order_id`, `razorpay_payment_id` (high-cardinality IDs cause memorization).
2. `gateway_status`, `error_code`, `error_source`, `error_step`, `error_reason`, `error_description`.
3. `gateway_latency_ms` (only known after Razorpay responds).
4. `failure_category` (exists only after failure).
5. `recovery_strategy`, `action_taken_at`, `action_cost_inr`, `recovered`, `recovered_amount_inr`, `net_reward_inr`, `time_to_recovery_sec`.
6. Any rolling aggregate computed with `timestamp >= attempted_at` or using in-flight (non-terminal) payments.
7. Using `customer_id` directly as a categorical feature (use aggregated behavioral stats instead).

---

## 5. Recovery Intelligence (Thompson Sampling / Contextual Bandit)

Once a payment fails and is diagnosed, the Recovery Decision Engine chooses the best recovery action to maximize **expected recovered revenue** while avoiding unnecessary retry spam.

### 5.1 Decision Engine Formulation
- **When triggered:** Terminal failure (`payment_failed == 1`).
- **Action guardrails:**
  - `risk_or_fraud_block`: suppress automated retries and force `no_action_manual_review`.
  - `invalid_instrument`: restrict to customer-update actions only (`payment_link_whatsapp`, `email_reminder_link`, `suggest_alternate_method`) — never blind auto-retry.
- **Policy:**
  - **MVP:** Beta-Bernoulli **Thompson Sampling** grouped by `(failure_category, payment_method)` segment (simple, interpretable, no heavy infra).
  - **Future upgrade:** **Contextual Bandit** (e.g., LinUCB or logistic contextual Thompson Sampling) using the full context vector below.

### 5.2 Context Features (State $s$)
- `failure_category` (from Diagnosis model or rule mapper)
- `amount_inr` (bucketed or log-scaled for segment bandits)
- `payment_method` & `issuer_bank`
- `attempt_number`
- `is_recurring`
- `order_hour` & `is_weekend`
- `customer_past_fail_rate_30d`
- `predicted_failure_prob` (optional output from T0 model)
- `issuer_fail_rate_1h` (avoid retrying immediately during an active outage)

### 5.3 Action Space (Recovery Strategies $A$)

| Action ID (`recovery_strategy`) | Description | Best Suited For | Estimated Cost |
| :--- | :--- | :--- | :--- |
| `immediate_retry` | Auto-retry within 1–2 minutes on same method | `network_timeout` | Very low |
| `delayed_retry_30m` | Retry after 30 minutes | `issuer_downtime` | Very low |
| `delayed_retry_24h` | Retry next day (e.g., after salary/limit reset) | `insufficient_funds`, `limit_exceeded` | Low |
| `payment_link_whatsapp` | Send Razorpay payment link via WhatsApp/SMS | `authentication_failed`, `invalid_instrument` | Medium (messaging fee) |
| `email_reminder_link` | Send email reminder with retry/update-method link | `insufficient_funds`, `invalid_instrument` | Low |
| `suggest_alternate_method` | Prompt customer to switch rail (e.g., card → UPI) | `issuer_downtime`, `limit_exceeded` | Low |
| `no_action_manual_review` | Do not retry automatically; flag for review | `risk_or_fraud_block` | Zero retry risk |

### 5.4 Reward & Outcome Labels

| Field | Type | Allowed Values | Description |
| :--- | :--- | :--- | :--- |
| `recovered` | `integer` | `0` = not recovered, `1` = recovered | Primary binary reward used by Beta-Bernoulli Thompson Sampling. |
| `recovered_amount_inr` | `float` | `>= 0.0` | Amount recovered (`amount_inr` if `recovered == 1`, else `0.0`). |
| `action_cost_inr` | `float` | `>= 0.0` | Estimated messaging/operational cost of executing the action. |
| `net_reward_inr` | `float` *(derived)* | real number | `recovered_amount_inr - action_cost_inr` (computed for evaluation / revenue-weighted bandits; no separate DB column needed). |
| `time_to_recovery_sec` | `integer` | `>= 0` or `null` | Seconds from failure event until successful recovery payment (`null` if not recovered). |

> **Policy parameter (not a row column):** `recovery_window_hours` defaults to `48` hours — if no recovery completes within this window, label the attempt `recovered = 0`.

### 5.5 Evaluation Metrics
- **Recovery Rate:** $\frac{\text{Recovered Failures}}{\text{Total Recoverable Failures}}$
- **Revenue Recovery Rate:** $\frac{\sum \text{recovered\_amount\_inr}}{\sum \text{failed\_amount\_inr}}$
- **Net Uplift vs. Baseline:** Compare Thompson Sampling policy against a static rule baseline (e.g., always `immediate_retry` or `delayed_retry_24h`).
- **Cumulative Regret (simulation):** Track how quickly Thompson Sampling converges on the optimal strategy per failure segment.
- **Retry Efficiency:** Recoveries per 100 attempts (penalizes excessive spam).

---

## 6. Backend Coordination Contract (For Shivam)

> **Important:** This section is a **data contract**, not a strict PostgreSQL DDL. Shivam owns the database schema design, indexing, migrations, and Razorpay integration. Aligning on these field names and types keeps ML and Backend seamlessly compatible.

### 6.1 Naming Conventions
- Use `snake_case` everywhere (PostgreSQL columns, JSON API payloads, Pandas DataFrames).
- Store timestamps in **UTC ISO 8601** (e.g., `2026-12-31T14:30:00Z`).
- Express money in **INR decimals** (`amount_inr`) at the ML API boundary (or consistently document conversion from Razorpay paise `amount / 100`).
- Use lowercase enum strings exactly as listed above.

### 6.2 Recommended Logical Entities

1. **Payment Attempts (Core MVP)**
   - **Required (Stored):** `payment_id`, `order_id`, `customer_id`, `attempted_at`, `amount_inr`, `currency`, `payment_method`, `is_international`, `is_recurring`, `attempt_number`, `gateway_status`, `payment_failed`
   - **Optional (Future / Enhanced):** `card_network`, `card_type`, `issuer_bank`, `device_type`, `error_code`, `error_source`, `error_step`, `error_reason`, `error_description`, `gateway_latency_ms`, `razorpay_payment_id`
   - *Note:* Derived T0 features (`order_hour`, `order_day_of_week`, `is_weekend`, `customer_tenure_days`, `customer_past_*`, `merchant_method_fail_rate_24h`, `issuer_fail_rate_1h`) are computed from `attempted_at`, customer signup date, and completed historical attempts.

2. **ML Predictions Log (Optional in MVP, Recommended)**
   - Stores `payment_id`, `model_version`, `predicted_failure_prob`, `risk_band` (`low` `< 0.20`, `medium` `0.20–0.49`, `high` `>= 0.50`), `failure_category` (if failed), `created_at`

3. **Recovery Actions & Outcomes (Core for Recovery Intelligence)**
   - **Required (Stored):** `recovery_id`, `payment_id`, `failure_category`, `recovery_strategy`, `action_taken_at`, `recovered`, `recovered_amount_inr`
   - **Optional (Future / Enhanced):** `policy_name` (`thompson_v1`, `baseline`), `propensity_score` *(contextual bandit only)*, `action_cost_inr`, `time_to_recovery_sec`

### 6.3 Example FastAPI Payload Shapes (Future Contract)

**Prediction Request (`POST /api/v1/ml/predict-failure` — future):**
```json
{
  "payment_id": "pay_demo_001",
  "amount_inr": 1499.00,
  "currency": "INR",
  "payment_method": "upi",
  "card_network": null,
  "card_type": null,
  "issuer_bank": "HDFC",
  "is_international": false,
  "is_recurring": false,
  "attempt_number": 1,
  "order_hour": 21,
  "order_day_of_week": 4,
  "is_weekend": false,
  "device_type": "mobile",
  "customer_tenure_days": 120,
  "customer_past_attempts_30d": 5,
  "customer_past_fail_rate_30d": 0.20,
  "merchant_method_fail_rate_24h": 0.09,
  "issuer_fail_rate_1h": 0.14
}
```

**Prediction Response:**
```json
{
  "payment_id": "pay_demo_001",
  "predicted_failure_prob": 0.31,
  "risk_band": "medium",
  "model_version": "xgb-v0.1.0"
}
```

**Recovery Decision Request (`POST /api/v1/ml/recommend-recovery` — future):**
```json
{
  "payment_id": "pay_demo_001",
  "failure_category": "issuer_downtime",
  "amount_inr": 1499.00,
  "payment_method": "upi",
  "issuer_bank": "HDFC",
  "attempt_number": 1,
  "is_recurring": false,
  "issuer_fail_rate_1h": 0.14
}
```

**Recovery Outcome Feedback (`POST /api/v1/ml/recovery-feedback` — future):**
```json
{
  "recovery_id": "rec_demo_001",
  "payment_id": "pay_demo_001",
  "recovery_strategy": "delayed_retry_30m",
  "recovered": 1,
  "recovered_amount_inr": 1499.00,
  "time_to_recovery_sec": 1920
}
```
