# PayRevive — FastAPI Integration Specification (For Shivam)

**Purpose:** Contract for integrating `T0`, `SHAP`, `T1`, and `T2` into `backend/app/api/routes/` using Pydantic schemas matching the actual ML functions.

> **Important:** Do **not** assume production readiness. All models are evaluated on **synthetic `v0.4` data**, and `ts-beta-v0.4.0` has **not** beaten the rule-based baseline offline yet.

---

## 1. Recommended Model Loading Pattern

Load all artifacts **once at FastAPI startup** using `lifespan` (never reload per request):
- `ml/models/v04/failure_prediction_pipeline.joblib` → `app.state.t0_model`
- `ml/models/v04/failure_diagnosis_pipeline.joblib` → `app.state.t1_model`
- `ml/models/v04/recovery/thompson_state.json` → `app.state.t2_engine`
- Optional: `shap.TreeExplainer(app.state.t0_model.named_steps["model"])` → `app.state.t0_explainer`

If an artifact fails to load or is missing, log the error clearly and return `503 Service Unavailable` for ML endpoints (keep `GET /health` and payment checkout alive — **graceful degradation**).

---

## 2. Endpoints

### 2.1 `POST /api/v1/ml/predict-failure` (T0)

**When called:** Pre-payment (`T0`), **before** calling Razorpay.

**Request JSON (exact `21` `T0_FEATURES_V04` + `payment_id`):**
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
  "day_of_month": 27,
  "is_month_end": true,
  "days_until_month_end": 4,
  "device_type": "mobile",
  "customer_tenure_days": 120,
  "customer_past_attempts_30d": 5,
  "customer_past_fail_rate_30d": 0.20,
  "merchant_method_fail_rate_24h": 0.11,
  "issuer_fail_rate_1h": 0.18,
  "include_explanation": false
}
```

**Response JSON (`200 OK`):**
```json
{
  "payment_id": "pay_demo_001",
  "predicted_failure_prob": 0.1842,
  "risk_band": "low",
  "alert_flag": true,
  "threshold_used": 0.169306,
  "model_version": "xgb-v0.4.0",
  "top_risk_factors": null
}
```

> **Note:** `risk_band` uses `ml.src.features.risk_band_from_prob()`: `low` (`< 0.20`), `medium` (`0.20–0.49`), `high` (`>= 0.50`). `alert_flag` uses `prob >= 0.169306` (`best_f1` threshold from `failure_prediction_metadata.json`).

---

### 2.2 `POST /api/v1/ml/diagnose` (T1)

**When called:** After a Razorpay failure webhook (`T1`), **only** when payment status is `failed`.

**Request JSON (`21` T0 features + `5` T1 gateway fields):**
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
  "day_of_month": 27,
  "is_month_end": true,
  "days_until_month_end": 4,
  "device_type": "mobile",
  "customer_tenure_days": 120,
  "customer_past_attempts_30d": 5,
  "customer_past_fail_rate_30d": 0.20,
  "merchant_method_fail_rate_24h": 0.11,
  "issuer_fail_rate_1h": 0.18,
  "error_code": "GATEWAY_ERROR",
  "error_source": "gateway",
  "error_step": "payment_authorization",
  "error_reason": "payment_timed_out",
  "gateway_latency_ms": 11200
}
```

**Response JSON (`200 OK`, exact output of `predict_diagnosis()`):**
```json
{
  "payment_id": "pay_demo_001",
  "failure_category": "network_timeout",
  "confidence": 0.8412,
  "probabilities": {
    "insufficient_funds": 0.0012,
    "issuer_downtime": 0.1421,
    "network_timeout": 0.8412,
    "authentication_failed": 0.0020,
    "risk_or_fraud_block": 0.0010,
    "invalid_instrument": 0.0015,
    "limit_exceeded": 0.0010,
    "other_unknown": 0.0100
  },
  "model_version": "diag-xgb-v0.4"
}
```

---

### 2.3 `POST /api/v1/ml/recommend-recovery` (T2 Decision)

**Request JSON (maps directly to `RecoveryContext`):**
```json
{
  "payment_id": "pay_demo_001",
  "failure_category": "network_timeout",
  "payment_method": "upi",
  "amount_inr": 1499.00,
  "retry_count": 0,
  "hours_since_failure": 0.1,
  "already_recovered": false,
  "customer_consent": true,
  "previous_actions": []
}
```

**Response JSON (`200 OK`, exact output of `engine.recommend(ctx)`):**
```json
{
  "payment_id": "pay_demo_001",
  "recovery_strategy": "immediate_retry",
  "segment_used": "network_timeout|upi",
  "eligible_strategies": [
    "immediate_retry",
    "delayed_retry_30m",
    "suggest_alternate_method"
  ],
  "sampled_scores": {
    "immediate_retry": 0.6741,
    "delayed_retry_30m": 0.4912,
    "suggest_alternate_method": 0.3620
  },
  "posterior_means": {
    "immediate_retry": 0.6540,
    "delayed_retry_30m": 0.4981,
    "suggest_alternate_method": 0.3511
  },
  "estimated_cost_inr": 0.25,
  "blocked_reason": null,
  "policy_version": "ts-beta-v0.4.0"
}
```

---

### 2.4 `POST /api/v1/ml/recovery-feedback` (T2 Update)

**Request JSON (maps directly to `engine.record_outcome()`):**
```json
{
  "payment_id": "pay_demo_001",
  "failure_category": "network_timeout",
  "payment_method": "upi",
  "strategy": "immediate_retry",
  "recovered": 1,
  "recovered_amount_inr": 1499.00,
  "action_cost_inr": 0.25,
  "time_to_recovery_sec": 95
}
```

**Response JSON (`200 OK`):**
```json
{
  "segment": "network_timeout|upi",
  "strategy": "immediate_retry",
  "binary_reward": 1,
  "net_reward_inr": 1498.75
}
```

---

## 3. Validation & Error Handling

| Condition | HTTP Status | Recommended Behavior |
| :--- | :---: | :--- |
| Invalid enum / negative `amount_inr` / missing required field | `422 Unprocessable Entity` | Reject via Pydantic field validators |
| `recovered` not in `{0, 1}` or unknown `strategy` | `400 Bad Request` | Return clear message from `ValueError` |
| ML artifact missing / failed to load | `503 Service Unavailable` | Return fallback flag; **never block checkout** |
| Unexpected inference exception | `500 Internal Server Error` | Log traceback with `payment_id`; fall back to rule baseline (`RULE_BASELINE_ACTION`) |
| `already_recovered=true` or `hours_since_failure > 48` | `200 OK` | Return `recovery_strategy: null`, populated `blocked_reason` |

- **Money conversion:** Always convert Razorpay paise → INR (`amount_paise / 100.0`) before calling T0/T1/T2.
- **Timezone:** Store DB timestamps in **UTC**; derive `order_hour`, `order_day_of_week`, `is_weekend`, `day_of_month`, `is_month_end`, `days_until_month_end` in **IST (`UTC+05:30`)**.
- **Rolling features:** Compute `customer_past_*`, `merchant_method_fail_rate_24h`, and `issuer_fail_rate_1h` **strictly** from completed (terminal) attempts with `attempted_at < current_attempted_at`.
