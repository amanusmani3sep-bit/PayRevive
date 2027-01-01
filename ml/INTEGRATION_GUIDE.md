# PayRevive — Step-by-Step ML Integration Guide (For Shivam)

> **Reminder:** Current models are trained and evaluated on **synthetic `v0.4` data** only, and `ts-beta-v0.4.0` has **not** beaten the rule-based baseline in offline evaluation yet. Treat ML outputs as **advisory/demo signals** during Test Mode integration.

---

## Step 1 — Environment Setup

1. Ensure backend environment has Python packages from `ml/requirements.txt` (excluding `matplotlib`/`pytest` if not needed in backend).
2. Confirm `PayRevive/` root is on `PYTHONPATH` so `from ml.src...` imports work cleanly from `backend/`.
3. Verify all 3 frozen artifacts exist:
   - `ml/models/v04/failure_prediction_pipeline.joblib`
   - `ml/models/v04/failure_diagnosis_pipeline.joblib`
   - `ml/models/v04/recovery/thompson_state.json`

## Step 2 — Load Models Once on Startup

Create a small loader module in backend (e.g., `backend/app/services/ml_service.py`) that loads `t0_model`, `t1_model`, and `t2_engine` inside FastAPI's `lifespan` handler. **Never** call `joblib.load()` inside a route function.

## Step 3 — Call T0 Before Payment Execution

1. Convert Razorpay order amount from paise to `amount_inr`.
2. Compute IST calendar fields from `attempted_at`: `order_hour`, `order_day_of_week`, `is_weekend`, `day_of_month`, `is_month_end` (`day >= 25`), `days_until_month_end`.
3. Query completed historical attempts with **`timestamp < attempted_at`** (exclude pending payments!) to fill:
   - `customer_tenure_days`
   - `customer_past_attempts_30d`
   - `customer_past_fail_rate_30d` (`None` if `0` attempts)
   - `merchant_method_fail_rate_24h` (`None` if `< 5` attempts)
   - `issuer_fail_rate_1h` (`None` if `< 2` attempts)
4. Call `t0_model.predict_proba(pd.DataFrame([payload])[T0_FEATURES_V04])[0, 1]`.
5. Store `(payment_id, predicted_failure_prob, risk_band, model_version)` for audit/dashboard.

## Step 4 — Call T1 Only After a Payment Fails

When Razorpay webhook reports `payment.failed`:
1. Map Razorpay error object (`error_code`, `error_source`, `error_step`, `error_reason`) and measured `gateway_latency_ms`.
2. Combine with the saved `T0` features from Step 3.
3. Call `predict_diagnosis(t1_model, pd.DataFrame([t1_payload]))[0]`.
4. Do **not** pass `payment_failed`, `gateway_status`, or any `T2` fields.

## Step 5 — Call T2 to Select a Recovery Action

1. Build `RecoveryContext` using `failure_category` (from T1), `payment_method`, `amount_inr`, `retry_count`, `hours_since_failure`, `already_recovered`, `customer_consent`, and `previous_actions`.
2. Call `decision = t2_engine.recommend(ctx)`.
3. If `decision["recovery_strategy"] is None`, respect `decision["blocked_reason"]` and take **no action**.
4. Log the recommended action and `policy_version` in PostgreSQL.

## Step 6 — Record T2 Outcomes (Feedback Loop)

When a recovery attempt succeeds (or after `48h` elapses with no success):
1. Call `t2_engine.record_outcome(failure_category, payment_method, strategy, recovered, recovered_amount_inr, action_cost_inr, time_to_recovery_sec)`.
   - Note: `record_outcome()` automatically treats recoveries with `time_to_recovery_sec > 48 * 3600` as `binary_reward = 0`.
2. **Idempotency:** Guarantee each `recovery_id` calls `record_outcome()` **at most once** (prevent double-counting).
3. **Concurrency:** Persist `thompson_state.json` behind a lock (or move `Beta(alpha, beta)` rows into PostgreSQL before running multiple Uvicorn workers).

## Step 7 — Handling Model Errors & Unavailable Predictions

- **Never block checkout** if T0 fails or times out — default to proceeding with the Razorpay payment and log `ml_status = "unavailable"`.
- If T1 fails, fall back to `"other_unknown"` so T2 applies conservative guardrails.
- If T2 fails, fall back to `RULE_BASELINE_ACTION[failure_category]` from `ml/src/recovery_engine.py` (which enforces safe category defaults; still check consent, duplicates, and retry limits!).
- If `customer_consent` is unknown, default to `False` (never send WhatsApp/email without explicit consent).
