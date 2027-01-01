# PayRevive T1 — Post-Payment Failure Diagnosis Report (`v0.4`)

> **Note:** All metrics are evaluated on **synthetic `v0.4` failed payments** (`train=5,204`, `val=1,568`, `test=1,597`). Do **not** treat synthetic scores as real-world Razorpay performance.

**Selected Model:** `xgboost` (`diag-xgb-v0.4`)  
**Best Params:** `{'n_estimators': 250, 'max_depth': 4, 'learning_rate': 0.05, 'balanced_weights': False}`  
**Saved Artifact:** `ml/models/v04/failure_diagnosis_pipeline.joblib`  
**Selection Metric:** Validation **Macro-F1** (test set untouched until final evaluation)

## Error Metadata Shortcut Audit
- **`45%` of failed rows** carry shared/ambiguous `error_reason` values mapped across multiple categories (`['authentication_failed', 'bank_declined', 'payment_processing_failed', 'payment_timed_out', 'transaction_declined']`) — diagnosis is **not** a trivial 1-to-1 lookup.
- `error_description` has exact 1-to-1 cardinality (`21` unique strings) with `error_reason` in synthetic `v0.4`, so it is excluded from the primary tabular model to avoid redundant duplication.

## Validation Model Comparison

| Model | Macro-F1 | Weighted-F1 | Balanced Acc | Macro ROC-AUC (OVR) |
| :--- | :---: | :---: | :---: | :---: |
| `majority_baseline` | 0.0514 | 0.1065 | 0.1250 | 0.5000 |
| `logistic_regression` | **0.8179** | 0.8312 | 0.8401 | 0.9881 |
| `random_forest` | **0.8575** | 0.8572 | 0.8487 | 0.9901 |
| `hist_gradient_boosting` | **0.8552** | 0.8549 | 0.8444 | 0.9892 |
| `xgboost` | **0.8690** | 0.8686 | 0.8431 | 0.9898 |

## Final Untouched Test Set Metrics

| Scope | Macro-F1 | Weighted-F1 | Balanced Acc | Macro ROC-AUC (OVR) |
| :--- | :---: | :---: | :---: | :---: |
| Majority Baseline | 0.0490 | 0.0954 | 0.1250 | 0.5000 |
| **`xgboost` (All Test Failures, `n=1,597`)** | **0.8695** | **0.8727** | **0.8436** | **0.9907** |
| `xgboost` (Ambiguous `error_reason` Subset, `n=722`) | 0.4859 | 0.6801 | 0.4740 | N/A |

## Per-Class Classification Report (Test Set)

```text
precision    recall  f1-score   support

   insufficient_funds     0.8075    0.9383    0.8680       389
      issuer_downtime     0.9467    0.7273    0.8226       220
      network_timeout     0.8142    0.9669    0.8840       272
authentication_failed     0.9520    0.9636    0.9577       247
  risk_or_fraud_block     0.9538    0.7381    0.8322        84
   invalid_instrument     0.8794    0.7848    0.8294       158
       limit_exceeded     0.9187    0.8077    0.8596       182
        other_unknown     1.0000    0.8222    0.9024        45

             accuracy                         0.8741      1597
            macro avg     0.9091    0.8436    0.8695      1597
         weighted avg     0.8831    0.8741    0.8727      1597
```

## Top Diagnosis Signals (Model-Native, Non-Causal)

1. `error_code_GATEWAY_ERROR` — `0.13702`
2. `error_reason_insufficient_funds` — `0.11317`
3. `error_step_payment_authentication` — `0.07403`
4. `error_reason_unmapped_gateway_error` — `0.05080`
5. `error_reason_daily_limit_exceeded` — `0.04650`
6. `error_source_bank` — `0.03775`
7. `error_reason_per_txn_limit_exceeded` — `0.03730`
8. `error_reason_invalid_vpa` — `0.03470`
9. `error_source_internal` — `0.03383`
10. `error_code_BAD_REQUEST_ERROR` — `0.03038`

## Plots
- `ml/reports/t1/confusion_matrix.png`
- `ml/reports/t1/feature_importance.png`

## Limitations
- Minority classes (`other_unknown`: `45` test rows; `risk_or_fraud_block`: `84` test rows) naturally have higher variance and harder separation when sharing ambiguous gateway codes (`bank_declined`, `payment_processing_failed`).
- Feature importances reflect **associations**, not causation.
- Must be retrained/recalibrated once real Razorpay webhook error codes are logged.
