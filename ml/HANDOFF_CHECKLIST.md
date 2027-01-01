# PayRevive — ML Handoff Checklist (For Shivam)

> **Status:** Handoff complete for **Test Mode / portfolio integration**. **Not** validated on real-world Razorpay data yet.

---

## 1. Files Shivam Needs

- **Docs & Contracts:**
  - `ml/ML_HANDOFF.md`
  - `ml/API_INTEGRATION_SPEC.md`
  - `ml/INTEGRATION_GUIDE.md`
  - `docs/ml_schema.md`
- **Python Modules (importable from repo root):**
  - `ml/src/schema_v04.py` (`T0_FEATURES_V04`, enums)
  - `ml/src/features.py` (`T0FeatureEngineer`, `risk_band_from_prob`)
  - `ml/src/failure_diagnosis.py` (`predict_diagnosis`)
  - `ml/src/recovery_engine.py` (`RecoveryContext`, `ThompsonSamplingEngine`, `RULE_BASELINE_ACTION`)
  - `ml/src/explainability.py` *(optional, for live SHAP)*
- **Frozen `v0.4` Artifacts:**
  - `ml/models/v04/failure_prediction_pipeline.joblib`
  - `ml/models/v04/failure_prediction_metadata.json`
  - `ml/models/v04/failure_diagnosis_pipeline.joblib`
  - `ml/reports/t1/failure_diagnosis_metadata.json`
  - `ml/models/v04/recovery/thompson_state.json`
- **Dependencies:** `ml/requirements.txt`

---

## 2. Integration Requirements

- [ ] Install runtime ML dependencies (`numpy`, `pandas`, `scikit-learn`, `xgboost`, `joblib`, optional `shap`) in backend runtime / Docker image.
- [ ] Load `t0_model`, `t1_model`, and `t2_engine` once at FastAPI startup (`lifespan`).
- [ ] Convert Razorpay paise → `amount_inr` (`paise / 100.0`).
- [ ] Store timestamps in UTC; compute calendar features (`order_hour`, `day_of_month`, `is_month_end`, `days_until_month_end`, `is_weekend`) in IST (`UTC+05:30`).
- [ ] Compute rolling stats strictly from completed (`captured`/`failed`) historical payments with `timestamp < attempted_at`.
- [ ] Guard T2 feedback calls with idempotency (one `record_outcome()` per `recovery_id`).
- [ ] Protect `thompson_state.json` writes with a lock (or migrate Beta arm state into PostgreSQL for multi-worker deployments).
- [ ] Keep `customer_consent` defaulting to `False` when unknown.
- [ ] Implement graceful fallbacks so ML errors never block checkout.

---

## 3. Testing Checklist

- [ ] Run `ml\.venv\Scripts\python.exe -m pytest ml\tests -v` after environment setup.
- [ ] Verify `POST /api/v1/ml/predict-failure` returns valid probability (`0..1`) and `risk_band`.
- [ ] Verify `POST /api/v1/ml/predict-failure` handles `null` optional/cold-start fields (`card_network`, `issuer_bank`, `device_type`, `customer_past_fail_rate_30d`, `issuer_fail_rate_1h`).
- [ ] Verify `POST /api/v1/ml/diagnose` returns one of the 8 canonical categories and probabilities summing to `~1.0`.
- [ ] Verify `POST /api/v1/ml/recommend-recovery` enforces `risk_or_fraud_block` → `no_action_manual_review` and `invalid_instrument` → no auto-retry.
- [ ] Verify `POST /api/v1/ml/recovery-feedback` ignores late recoveries (`> 48h`) as `binary_reward = 0`.
- [ ] Verify checkout succeeds gracefully when ML artifacts are temporarily unavailable (`503` / fallback logged).

---

## 4. Known Limitations & Unresolved Issues

- **Synthetic data only:** All offline metrics (`T0 PR-AUC 0.3016`, `T1 Macro-F1 0.8695`, `T2 Rec 39.67%`) are from synthetic `v0.4` data — real-world performance is unmeasured.
- **T2 vs Rule Baseline:** Thompson Sampling (`39.67%`) has **not** beaten the fixed rule-based baseline (`42.09%`) in current offline matched-action replay.
- **T2 MVP scope:** Beta-Bernoulli segmented bandit, not a full contextual bandit; optimizes binary recovery rate rather than revenue-weighted net reward.
- **Missing `new (<30d)` test cohort:** `v0.4` test set contains `0` customers with tenure `< 30d` due to fixed 5,000 customer pool.
- **Real Razorpay error mapping:** Backend will need a small mapping layer from real Razorpay webhook error codes/reasons to the `v0.4` enum values once live test webhooks arrive.
- **Concurrent T2 persistence:** JSON state file needs locking or DB migration before multi-worker FastAPI deployment.
- **Backend `requirements.txt`:** Does not yet include ML packages (intentional — backend integration has not started).
