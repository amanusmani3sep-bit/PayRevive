# PayRevive T2 — Recovery Intelligence Report (`ts-beta-v0.4.0`)

> **Important Disclaimer:** Evaluation below is **observational matched-action offline replay** on **synthetic `v0.4` data**. It does **not** fabricate unobserved counterfactual outcomes, and it does **not** prove real-world causal uplift.

## Architecture
- **Algorithm:** Segmented Beta-Bernoulli **Thompson Sampling MVP** (`Beta(alpha, beta)` per `(failure_category, payment_method)` segment with fallback to `failure_category` when `< 20` observations).
- **Posterior State Saved:** `ml/models/v04/recovery/thompson_state.json`
- **Training History:** `5,204` chronological failed payments from `train.parquet`.
- **Evaluation Set:** `1,597` untouched failed payments from `test.parquet`.

## Offline Matched-Action Replay Comparison (Test Set)

| Policy | Matched `n` | Recovery Rate | Recovered Revenue (INR) | Action Cost (INR) | Net Reward (INR) | Avg Net / Case (INR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Thompson Sampling (`ts-beta-v0.4.0`)** | `421` | **`39.67%`** | `₹543,563.77` | `₹182.15` | `₹543,381.62` | **`₹1,290.69`** |
| Rule-Based Baseline | `411` | `42.09%` | `₹564,976.30` | `₹188.10` | `₹564,788.20` | `₹1,374.18` |
| Random Eligible Baseline | `394` | `36.29%` | `₹445,478.48` | `₹211.05` | `₹445,267.43` | `₹1,130.12` |
| Observed Logged Policy (All) | `1597` | `32.62%` | `₹1,690,502.54` | `₹902.65` | `₹1,689,599.89` | `₹1,057.98` |

## Recovery Rate by Failure Category

| Failure Category | Observed `n` | Observed Rec % | TS Matched `n` | TS Matched Rec % | TS Avg Net (INR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `insufficient_funds` | `389` | `27.25%` | `82` | `43.90%` | `₹1,395.20` |
| `issuer_downtime` | `220` | `41.82%` | `44` | `54.55%` | `₹761.87` |
| `network_timeout` | `272` | `40.07%` | `59` | `67.80%` | `₹2,442.75` |
| `authentication_failed` | `247` | `30.36%` | `48` | `33.33%` | `₹1,066.93` |
| `risk_or_fraud_block` | `84` | `0.00%` | `84` | `0.00%` | `₹0.00` |
| `invalid_instrument` | `158` | `50.00%` | `64` | `51.56%` | `₹1,728.78` |
| `limit_exceeded` | `182` | `29.67%` | `34` | `52.94%` | `₹2,631.73` |
| `other_unknown` | `45` | `13.33%` | `6` | `0.00%` | `₹-0.38` |

## Guardrails Enforced
- `risk_or_fraud_block`: `no_action_manual_review` only.
- `invalid_instrument`: customer-action/alternate-method only (no blind retry).
- `authentication_failed`, `insufficient_funds`, `limit_exceeded`: category-specific safe subsets.
- Operational limits: `max_retries=3`, duplicate action & repeat WhatsApp/email prevention, `48h` recovery window, no action after successful recovery, consent required for customer communication.

## Reward Definitions
- **Binary reward (Beta updates):** `recovered ∈ {0, 1}` (`0` if unrecovered or `time_to_recovery_sec > 48h`).
- **Financial net reward:** `recovered_amount_inr - action_cost_inr`.

## Limitations
- **Not a full contextual bandit:** Ignores continuous features (amount, hour, issuer outage rate) beyond `(failure_category, payment_method)` segmenting.
- **Offline replay bias:** Matched-action replay evaluates only rows where the policy agrees with the historical logged action; true uplift requires online A/B / shadow-to-live bandit testing on Razorpay.
- **Binary reward focus:** Posterior updates optimize recovery *probability*, not revenue-weighted expected value (`amount_inr × p - cost`).

## Plots
- `ml/reports/t2/strategy_distribution.png`
- `ml/reports/t2/category_recovery_rates.png`
