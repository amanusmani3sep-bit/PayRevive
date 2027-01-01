# PayRevive — AI/ML Handoff Package (`v0.4`)

**ML Owner:** AI/ML & Recovery Intelligence Lead  
**Backend Owner:** Shivam (FastAPI, PostgreSQL, Next.js UI, Razorpay Test Mode)  
**Dataset Version:** `v0.4` (synthetic — `77,151` attempts, `40` columns, post 30-day burn-in)  
**Automated Test Suite:** `ml/tests/` (`47` tests)

> **Critical Disclaimer — Not Production-Ready Yet:**  
> All models and evaluations in this package are built and measured on **synthetic `v0.4` data**, **not** live Razorpay transactions. Do **not** claim real-world accuracy, revenue uplift, or production readiness until models are retrained, recalibrated, and shadow-tested on real gateway logs.

---

## 1. Overview of ML Modules

| Module | Stage | Algorithm & Version | Primary Input | Primary Output |
| :--- | :---: | :--- | :--- | :--- |
| **T0 — Failure Prediction** | Pre-payment | `XGBClassifier` (`xgb-v0.4.0`) inside sklearn `Pipeline` | `21` T0 pre-payment features (`T0_FEATURES_V04`) | `predicted_failure_prob` (`[0, 1]`), `risk_band` (`low`/`medium`/`high`) |
| **SHAP Explainability** | Pre-payment | `shap.TreeExplainer` on frozen `xgb-v0.4.0` | Transformed `64`-feature matrix from T0 `prep` step | Log-odds attributions (`base_value + Σ SHAP == raw margin`) |
| **T1 — Failure Diagnosis** | Post-failure | `XGBClassifier` (`diag-xgb-v0.4`) inside sklearn `Pipeline` | `21` T0 features + `5` T1 gateway fields (`26` total) | Predicted `failure_category` (8 classes), `confidence`, class probabilities |
| **T2 — Recovery Intelligence** | Post-diagnosis | Beta-Bernoulli Thompson Sampling MVP (`ts-beta-v0.4.0`) | `RecoveryContext` + strict guardrails | Safe `recovery_strategy`, `sampled_scores`, `estimated_cost_inr`, `blocked_reason` |

---

## 2. Exact Model & State Artifact Paths

| Artifact | Path | Format |
| :--- | :--- | :--- |
| T0 Failure Prediction Pipeline | `ml/models/v04/failure_prediction_pipeline.joblib` | `joblib` sklearn `Pipeline` (`prep` → `model`) |
| T0 Metadata & Thresholds | `ml/models/v04/failure_prediction_metadata.json` | JSON |
| T1 Failure Diagnosis Pipeline | `ml/models/v04/failure_diagnosis_pipeline.joblib` | `joblib` sklearn `Pipeline` (`prep` → `model`) |
| T1 Metadata & Metrics | `ml/reports/t1/failure_diagnosis_metadata.json` | JSON |
| T2 Thompson Posterior State | `ml/models/v04/recovery/thompson_state.json` | JSON (`Beta(alpha, beta)` per segment/category) |
| T2 Evaluation Summary | `ml/reports/t2/evaluation_summary.json` | JSON |
| SHAP Summary & Artifacts | `ml/reports/shap/shap_summary.json` (+ PNG/HTML plots) | JSON / PNG / HTML |

*(Legacy `v0.3` baseline artifacts remain preserved untouched under `ml/models/` and `ml/data/` with checksums in `ml/reports/v03_baseline_checksums.json` — **do not serve `v0.3`**, use `v0.4`.)*

---

## 3. Environment & Dependencies

- **Python:** `3.14.10` (tested in isolated `ml/.venv`)
- **Packages (`ml/requirements.txt`):**
  - `numpy>=2.0.0`, `pandas>=2.2.0`, `pyarrow>=18.0.0`
  - `scikit-learn>=1.5.0`, `xgboost>=2.1.0`, `joblib>=1.4.0`
  - `shap>=0.46.0` (only needed if serving live SHAP explanations)
  - `matplotlib>=3.9.0`, `pytest>=8.0.0` (reporting/testing only)

```powershell
# Reproduce ML environment
python -m venv ml\.venv
ml\.venv\Scripts\python.exe -m pip install -r ml\requirements.txt
ml\.venv\Scripts\python.exe -m pytest ml\tests -v
```

> **Backend `requirements.txt` note:** `backend/requirements.txt` currently lists only `fastapi` and `uvicorn`. Shivam will need to add the runtime ML packages (`numpy`, `pandas`, `scikit-learn`, `xgboost`, `joblib`, and optionally `shap`) or run ML inside a shared virtualenv / separate ML service.

---

## 4. How to Load & Call Each Module

### 4.1 T0 — Payment Failure Prediction (`xgb-v0.4.0`)

```python
import joblib
import pandas as pd
from ml.src.features import risk_band_from_prob
from ml.src.schema_v04 import T0_FEATURES_V04

t0_pipeline = joblib.load("ml/models/v04/failure_prediction_pipeline.joblib")

row = {
    "amount_inr": 1499.00,
    "currency": "INR",
    "payment_method": "upi",
    "card_network": None,
    "card_type": None,
    "issuer_bank": "HDFC",
    "is_international": False,
    "is_recurring": False,
    "attempt_number": 1,
    "order_hour": 21,
    "order_day_of_week": 4,
    "is_weekend": False,
    "day_of_month": 27,
    "is_month_end": True,
    "days_until_month_end": 4,
    "device_type": "mobile",
    "customer_tenure_days": 120,
    "customer_past_attempts_30d": 5,
    "customer_past_fail_rate_30d": 0.20,
    "merchant_method_fail_rate_24h": 0.11,
    "issuer_fail_rate_1h": 0.18,
}
X = pd.DataFrame([row])[T0_FEATURES_V04]
prob = float(t0_pipeline.predict_proba(X)[0, 1])
band = risk_band_from_prob(prob)  # "low" (<0.20), "medium" (<0.50), "high" (>=0.50)
```

- **Default validation-tuned `best_f1` threshold:** `0.169306` (`Test P=0.2857, R=0.4108, F1=0.3370`)
- **High-recall operating threshold (from val):** `0.099956` (`Test P=0.1995, R=0.6331, F1=0.3034`)

### 4.2 SHAP Explainability (Optional per-request)

```python
from ml.src.explainability import (
    build_explainer, get_transformed_feature_names, transform_for_model, explain_single_row
)

explainer = build_explainer(t0_pipeline)          # Create ONCE at startup!
names = [n.split("__", 1)[-1] for n in get_transformed_feature_names(t0_pipeline)]
X_t = transform_for_model(t0_pipeline, X)
sv = explainer.shap_values(X_t)[0]
base_val = float(explainer.expected_value)
```

### 4.3 T1 — Failure Diagnosis (`diag-xgb-v0.4`)

```python
import joblib
import pandas as pd
from ml.src.failure_diagnosis import predict_diagnosis

t1_pipeline = joblib.load("ml/models/v04/failure_diagnosis_pipeline.joblib")

failed_df = pd.DataFrame([{
    **row,                               # all 21 T0_FEATURES_V04
    "error_code": "GATEWAY_ERROR",
    "error_source": "gateway",
    "error_step": "payment_authorization",
    "error_reason": "payment_timed_out",
    "gateway_latency_ms": 11200,
}])
result = predict_diagnosis(t1_pipeline, failed_df)[0]
# -> {"failure_category": "network_timeout", "confidence": ..., "probabilities": {...}}
```

- **8 Classes:** `insufficient_funds`, `issuer_downtime`, `network_timeout`, `authentication_failed`, `risk_or_fraud_block`, `invalid_instrument`, `limit_exceeded`, `other_unknown`.
- **Excluded field:** `error_description` is intentionally excluded (exact 1-to-1 copy of `error_reason` in synthetic `v0.4`).

### 4.4 T2 — Recovery Intelligence (`ts-beta-v0.4.0`)

```python
from pathlib import Path
from ml.src.recovery_engine import RecoveryContext, ThompsonSamplingEngine

state_path = Path("ml/models/v04/recovery/thompson_state.json")
engine = ThompsonSamplingEngine.load(state_path)

ctx = RecoveryContext(
    payment_id="pay_demo_001",
    failure_category="issuer_downtime",
    payment_method="upi",
    amount_inr=1499.00,
    retry_count=0,
    hours_since_failure=0.1,
    already_recovered=False,
    customer_consent=True,
    previous_actions=[],
)
decision = engine.recommend(ctx)

# After observed outcome (within 48h window):
update_info = engine.record_outcome(
    failure_category="issuer_downtime",
    payment_method="upi",
    strategy=decision["recovery_strategy"],
    recovered=1,
    recovered_amount_inr=1499.00,
    action_cost_inr=decision["estimated_cost_inr"],
    time_to_recovery_sec=1920,
)
engine.save(state_path)
```

---

## 5. Offline Evaluation Summary (Synthetic `v0.4` Data Only)

- **T0 (`xgb-v0.4.0`):** Test `PR-AUC = 0.3016` (`2.89×` random baseline `0.1044`), `ROC-AUC = 0.7320`, `Brier = 0.0842` (`BSS = +0.0993`, `ECE = 0.0038`).
- **T1 (`diag-xgb-v0.4`):** Test `Macro-F1 = 0.8695`, `Weighted-F1 = 0.8727`, `Macro ROC-AUC = 0.9907`. On ambiguous `error_reason` rows (`45.2%` of test failures): `Macro-F1 = 0.4859`, `Weighted-F1 = 0.6801`.
- **T2 (`ts-beta-v0.4.0`, matched-action offline replay):**
  - Thompson Sampling: `39.67%` recovery (`n=421`, avg net `₹1,290.69`)
  - **Rule-based baseline: `42.09%` recovery (`n=411`, avg net `₹1,374.18`)** ← **Thompson Sampling has NOT beaten the rule-based baseline in the current offline evaluation.**
  - Random eligible baseline: `36.29%` (`n=394`, avg net `₹1,130.12`)
  - Observed logged policy: `32.62%` (`n=1,597`, avg net `₹1,057.98`)

---

## 6. Known Limitations
1. **Synthetic data only** — real Razorpay error distributions, bank latencies, and conversion rates will differ.
2. **T2 MVP is NOT a full contextual bandit** — ignores continuous features (`amount_inr`, `order_hour`, `issuer_fail_rate_1h`) beyond `(failure_category, payment_method)` segmenting.
3. **T2 has NOT beaten the rule-based baseline offline** (`39.67%` vs `42.09%`).
4. **No `new (<30d)` customers in `v0.4` test set** (fixed 5,000 customer pool aged past 30d by test window).
5. **No file-locking / DB-backed posterior store yet** — `thompson_state.json` is not safe for concurrent multi-worker writes in FastAPI without a lock or PostgreSQL table.
6. **SHAP does not prove causation** — attributes credit inside the fitted XGBoost trees only.
