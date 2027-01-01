# PayRevive — ML & Recovery Intelligence Roadmap

**Version:** `1.0.0`  
**Owner:** AI/ML & Recovery Intelligence Lead (coordinating with Shivam on Backend/DB/Razorpay)

---

## 1. End-to-End Architecture

```mermaid
flowchart TD
    A["Checkout Event (T0)<br/>Pre-payment features"] --> B["Failure Prediction Model<br/>(Scikit-learn / XGBoost)"]
    B --> C["Risk Score & SHAP Drivers"]
    A --> D["Razorpay Payment Execution (Shivam)"]
    D --> E{"Outcome (T1)"}
    E -->|captured| F["Log Success (payment_failed = 0)"]
    E -->|failed| G["Failure Diagnosis<br/>(Rule mapper + Classifier)"]
    G --> H["Thompson Sampling Bandit<br/>Select Recovery Action (T2)"]
    H --> I["Execute Retry / Link (Shivam)"]
    I --> J["Log Reward (recovered, amount)"]
    J --> H
```

---

## 2. Implementation Phases

| Phase | Milestone | Key Tasks | Exit Criteria |
| :-: | :--- | :--- | :--- |
| **1** | **ML Schema & Dataset Design** *(Current)* | Define T0/T1/T2 schema, failure categories, recovery actions, leakage rules, and backend contract (`ml_schema.md`, `ml_dataset_design.md`, `ml_pipeline_roadmap.md`). | Reviewed and aligned with Shivam. |
| **2** | **Synthetic Data Generator & EDA** | Write reproducible generator script (`seed` fixed) for ~50k attempts + bank outages + realistic recovery uplift. Run EDA notebook checking distributions, nulls, correlations, and class balance. | Validated Parquet/CSV dataset with zero leakage verified by unit tests. |
| **3** | **Payment Failure Prediction (Model 1)** | Train baseline (`LogisticRegression`) and tuned `XGBClassifier` on chronological split. Evaluate PR-AUC, ROC-AUC, F1, Recall, Brier Score. Apply probability calibration if needed. | XGBoost beats baseline on Validation & Test PR-AUC; saved artifact + version metadata. |
| **4** | **Failure Diagnosis (Model 2)** | Build deterministic Razorpay error-code → `failure_category` mapper as baseline, then train multi-class classifier for ambiguous/missing error codes using T0 + T1 features. | Macro-F1 target met; confusion matrix documented for all 8 categories. |
| **5** | **SHAP Explainability** | Generate global feature importance and per-prediction SHAP values for `XGBClassifier`. Format top 3–5 human-readable risk factors for the dashboard UI. | Clean JSON output of top positive/negative drivers per prediction. |
| **6** | **Recovery Decision Engine** | Implement Beta-Bernoulli **Thompson Sampling** segmented by `(failure_category, payment_method)` with hard-decline guardrails. Benchmark against static retry baselines via chronological simulation. | Demonstrated uplift in recovery rate & net recovered revenue vs. baseline. |
| **7** | **Backend Integration (with Shivam)** | Package inference functions cleanly for FastAPI (`/api/v1/ml/predict-failure`, `/api/v1/ml/diagnose` *(optional)*, `/api/v1/ml/recommend-recovery`, `/api/v1/ml/recovery-feedback`). Add Pydantic validation matching `ml_schema.md`. | End-to-end demo working in Razorpay Test Mode with real logged events. |
| **8** | **Monitoring & Retraining Readiness** | Track prediction drift, rolling PR-AUC / recovery rate, and bandit arm counts. Document how real Razorpay logs eventually replace synthetic training data. | Portfolio README metrics, architecture diagram, and reproducible runbook complete. |

---

## 3. Target Portfolio Folder Layout (Future Steps Only)

When we move into Phase 2+, keep ML code isolated and modular:

```text
ml/
├── data/                # Local synthetic datasets (gitignored if large)
├── notebooks/           # EDA & experiment notebooks
├── src/
│   ├── data_gen.py      # Realistic synthetic dataset generator
│   ├── features.py      # Preprocessing & rolling feature helpers
│   ├── train_failure.py # Model 1: Failure prediction training
│   ├── train_diagnosis.py # Model 2: Failure diagnosis training
│   ├── explain.py       # SHAP explanation helpers
│   └── bandit.py        # Thompson Sampling recovery engine
└── artifacts/           # Saved model pipelines & metrics JSON
```

---

## 4. Handoff Checklist for Shivam (Backend / DB / Razorpay)

- [ ] Review field names & allowed enum values in [ml_schema.md](ml_schema.md) before writing PostgreSQL migrations.
- [ ] Ensure every payment attempt stores a UTC `attempted_at` timestamp and terminal `gateway_status`.
- [ ] Capture Razorpay webhook error fields (`error_code`, `error_source`, `error_step`, `error_reason`, `error_description`) on failures.
- [ ] Keep `recovery_strategy` and `recovered` outcome fields linked back to `payment_id` for bandit feedback updates.
- [ ] Convert Razorpay paise to `amount_inr` (or agree explicitly on unit conversion) before calling ML inference endpoints.
- [ ] Agree on the `recovery_window_hours` (default `48h`) for labeling unrecovered failures as `recovered = 0`.
