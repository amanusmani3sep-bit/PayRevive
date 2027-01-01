# PayRevive — Deep Synthetic Dataset Quality Audit

**Audit Type:** Read-Only Quality, Realism, Shift & Leakage Audit  
**Dataset Audited:** `ml/data/payments_full.parquet` (`50,000` rows × `37` columns), `train.parquet` (`35,017`), `val.parquet` (`7,456`), `test.parquet` (`7,527`)  
**Source Files Inspected:** `ml/src/schema.py`, `ml/src/data_gen.py`, `ml/src/validate_data.py`, `ml/src/features.py`  
**Note:** No datasets, source files, models, or splits were modified during this audit.

---

## 1. Executive Summary

Schema validation passing (`0` errors) does **not** guarantee dataset realism or optimal ML learnability. This deep audit of the actual Parquet files reveals that **the dataset is structurally sound and leak-free at the T0/T1/T2 boundary**, **but synthetic design choices explain both the moderate PR-AUC (`~0.35`) and several realism gaps**:

| Severity | Finding | Key Numerical Evidence | Code Location |
| :---: | :--- | :--- | :--- |
| **Critical** | Impossible cross-method `error_reason` metadata in T1 | **`1,298 / 5,545` (`23.41%`)** failed rows have impossible method-error combos (e.g., Card + `upi_pin_failed`, UPI + `expired_card`) | `ml/src/data_gen.py:499-502`, `ml/src/schema.py:156-285` |
| **Critical** | 1-to-1 deterministic `error_reason → failure_category` mapping | **`16 / 16`** `error_reason` values map uniquely to 1 `failure_category` (trivial lookup for T1 ML model) | `ml/src/schema.py:156-285` |
| **High** | Unobservable `is_month_end` driver + severe split shift | `day >= 25` fails at **`17.14%`** vs `9.46–9.62%` (days 1–24); **`val` = `0.00%`** month-end (`8.78%` fail) vs **`test` = `37.27%`** (`12.38%` fail); missing from `T0_FEATURES` | `ml/src/data_gen.py:346, 440-441, 468-469` |
| **High** | Cold-start warm-up shift in `customer_past_attempts_30d` | Days 1–30: **`28.76%`** zero-history vs Days 31–90: **`3.64–3.82%`**; **PSI `tr→va = 0.2481`, `tr→te = 0.2842`** | `ml/src/data_gen.py:349-358` |
| **High** | Limited PR-AUC ceiling from unobserved latent noise + sparse outage signal | `cust_risk_bias ~ N(0,0.65)` & `in_outage (+2.35)` unobserved; `issuer_fail_rate_1h` null on **`25.60%`** (**`87.23%`** at IST 0–5h) | `ml/src/data_gen.py:232, 376, 472-473` |
| **Medium** | Unrealistic FIFO retry queue timing & `invalid_instrument` retries | **`135`** retries `< 60s` (`min = 0.0s`); **`137`** retries follow `invalid_instrument`; attempt 2 fails **`47.49%`**, attempt 3 **`81.20%`** | `ml/src/data_gen.py:277-292, 528-549` |
| **Medium** | Redundant / near-zero-signal features | `is_weekend` `p = 0.598` (`V = 0.0024`); `currency='USD'` is 100% subset of `is_international=True` (`713/713`); `amount_inr > 10k` only **`0.76%`** | `ml/src/data_gen.py:308-311, 466-467` |
| **Low** | Outage hours sampled in UTC instead of IST | `hour_offset ∈ [9, 22)` UTC = `14:30–03:30 IST`; `75.75%` of high-issuer-fail rows land in 14–23 IST | `ml/src/data_gen.py:68` |
| **Low** | Docstring mismatch: weekends are uniform, not weighted | `is_weekend = 28.76%` vs uniform `2/7 = 28.57%` | `ml/src/data_gen.py:81, 94` |
| **Low** | Same-second customer collisions (2 pairs / 4 rows) | Tie-dependent rolling history order for simultaneous events | `ml/src/data_gen.py:107-108`, `ml/src/validate_data.py:154-155` |
| **No Issue** | Schema, duplicates, T1/T2 nulls, order-split disjointness & T0 leakage | `0` duplicate rows/IDs, `0` order overlaps, `0` rolling mismatches across all `50,000` rows, `0` T1/T2 lifecycle violations | `ml/src/data_gen.py`, `ml/src/features.py` |

> **Bottom line:** Yes — **synthetic dataset design is a major factor** limiting PR-AUC (`~0.35`) and creating distribution shift between `val` and `test`. However, zero T0 leakage exists and the data is genuinely learnable (not broken noise).

---

## 2. Dataset Integrity (`payments_full.parquet`)

- **Shapes:** `full = (50,000, 37)`, `train = (35,017, 37)`, `val = (7,456, 37)`, `test = (7,527, 37)`
- **Duplicates:** `0` duplicate rows; `0` duplicate `payment_id`
- **Cardinality:** `48,671` unique `order_id`, `5,000` unique `customer_id`
- **Overall Failure Rate:** **`11.09%`** (`5,545 / 50,000`) — `train: 11.30%`, `val: 8.78%`, `test: 12.38%`
- **Timestamp Span:** `attempted_at` from `2026-09-01 00:00:00+00:00` to `2026-11-29 18:29:38+00:00`; `action_taken_at` up to `2026-11-30 17:20:52+00:00` (`0` violations where `action_taken_at <= attempted_at`)
- **Timestamp Collisions:** `436` rows share an exact `attempted_at` second; **`4` rows (`2` pairs)** share both `customer_id` and exact `attempted_at`
- **Order Grouping & Splits:**
  - `1`-attempt orders: `47,475` | `2`-attempt: `1,063` | `3`-attempt: `133` | `>3`: `0`
  - **Order overlaps:** `tr∩va = 0`, `tr∩te = 0`, `va∩te = 0`
  - **Strict chronological boundaries:** `train.max (Nov 3 00:50:53) < val.min (Nov 3 00:56:18)`, `val.max (Nov 16 10:01:48) < test.min (Nov 16 10:02:46)` — `0` rows cross boundaries
  - **Customer overlap (realistic returning customers):** `3,847 / 3,852` val customers and `3,791 / 3,797` test customers appeared in train
- **Rolling Feature Verification (All `50,000` rows):**
  - `customer_past_attempts_30d` mismatches: **`0`**
  - `customer_past_fail_rate_30d` mismatches: **`0`**
  - *(Note: `validate_data.py:149-158` only spot-checks the first 200 rows; full audit confirms exact match on all 50k rows.)*

### Null Rates (Non-Zero Columns)
| Column | Null Count | Null % | Type of Missingness |
| :--- | :---: | :---: | :--- |
| `card_network`, `card_type` | `34,935` | `69.87%` | Structural (non-card rails) |
| `issuer_bank` | `2,468` | `4.94%` | Operational (MCAR ~5%) |
| `device_type` | `1,441` | `2.88%` | Operational (**MAR**: `10.16%` recurring vs `1.96%` one-time) |
| `customer_past_fail_rate_30d` | `6,047` | `12.09%` | Cold start (`past_attempts_30d == 0`) |
| `merchant_method_fail_rate_24h` | `20` | `0.04%` | Cold start (`< 5` prior events) |
| `issuer_fail_rate_1h` | `12,799` | `25.60%` | Sparse cold start (`< 3` prior events/1h; `87.23%` at 0–5 IST) |
| `gateway_latency_ms` | `544` | `1.09%` | Operational (~2% failed, ~1% captured) |
| T1 error fields & `failure_category` | `44,455` | `88.91%` | Structural (`payment_failed == 0`) |
| T2 recovery fields | `44,455` | `88.91%` | Structural (`payment_failed == 0`) |
| `time_to_recovery_sec` | `48,107` | `96.21%` | Structural (`recovered != 1`) |

---

## 3. Feature-Level Statistical Analysis (`payment_failed`)

*(Statistical associations describe the generated sample — not real-world causal claims.)*

### 3.1 Categorical & Boolean Features (with 95% Wilson CIs & Chi-Square)
| Feature | Key Failure Rates (95% CI) | χ² | p-value | Cramér's V | Strength |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `attempt_number` | `1`: `10.00%` (`n=48,671`), `2`: **`47.49%`** (`n=1,196`), `3`: **`81.20%`** (`n=133`) | `2328.59` | `<1e-300` | **`0.2158`** | Strong |
| `payment_method` | `wallet`: `6.38%`, `upi`: `9.10%`, `card`: `13.70%`, `netbanking`: `16.34%` | `455.25` | `2.4e-98` | `0.0954` | Moderate |
| `is_international` | `False`: `10.60%`, `True`: **`26.34%`** | `380.17` | `1.1e-84` | `0.0872` | Moderate |
| `issuer_bank` | `HDFC`: `8.50%`, `ICICI`: `9.46%`, `KOTAK`: `9.62%`, `AXIS`: `12.21%`, `OTHER`: `13.81%`, `SBI`: **`15.17%`** | `343.17` | `4.5e-71` | `0.0828` | Moderate |
| `card_type` | `credit`: `11.99%`, `debit`: `14.07%`, `prepaid`: **`22.06%`** (`NaN`: `9.96%`) | `244.95` | `8.1e-53` | `0.0700` | Moderate |
| `is_recurring` | `False`: `10.31%`, `True`: `17.22%` | `240.55` | `3.0e-54` | `0.0694` | Moderate |
| `card_network` | `visa`: `12.41%`, `mastercard`: `13.17%`, `amex`: `16.01%`, `rupay`: `17.17%`, `other`: `18.59%` | `201.40` | `1.4e-41` | `0.0635` | Mild-Mod |
| `currency` | `INR`: `10.89%`, `USD`: `24.82%` *(100% subset of `is_international=True`)* | `136.97` | `1.2e-31` | `0.0523` | Redundant |
| `device_type` | `desktop`: `10.29%`, `tablet`: `10.32%`, `mobile`: `11.43%`, `NaN`: `12.49%` | `17.19` | `6.5e-4` | `0.0185` | Weak |
| `is_weekend` | `False`: `11.04%`, `True`: `11.21%` | `0.28` | **`0.598`** | **`0.0024`** | Near-zero |

### 3.2 Numerical Features
| Feature | All Mean (Med, SD) | `y=0` Mean | `y=1` Mean | Pearson `r` | Spearman `ρ` | SMD | Single-Feature Val ROC / PR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `customer_past_fail_rate_30d` | `0.111` (`0.000`, `0.224`) | `0.095` | `0.236` | `0.1989` | `0.1944` | **`+0.545`** | **`0.6544 / 0.1682`** |
| `issuer_fail_rate_1h` | `0.114` (`0.000`, `0.159`) | `0.103` | `0.192` | `0.1791` | `0.1653` | **`+0.510`** | `0.5918 / 0.1343` |
| `attempt_number` | `1.029` (`1.000`, `0.184`) | `1.015` | `1.141` | `0.2157` | `0.2097` | **`+0.425`** | `0.5473 / 0.1395` |
| `merchant_method_fail_rate_24h` | `0.110` (`0.097`, `0.058`) | `0.108` | `0.132` | `0.1349` | `0.1170` | **`+0.395`** | `0.5966 / 0.1241` |
| `amount_inr` | `1563.9` (`1001.0`, `1853.6`) | `1524.2` | `1881.4` | `0.0605` | `0.0406` | `+0.174` | `0.5416 / 0.1107` |
| `order_hour` | `15.00` (`16.0`, `5.58`) | `14.93` | `15.63` | `0.0396` | `0.0443` | `+0.127` | `0.5356 / 0.0959` |
| `customer_past_attempts_30d` | `2.79` (`3.0`, `1.88`) | `2.77` | `2.99` | `0.0376` | — | — | `0.5287 / 0.0974` |
| `customer_tenure_days` | `407.6` (`403.0`, `213.4`) | — | — | — | — | — | `0.4744 / 0.0816` |
| `order_day_of_week` | `3.03` (`3.0`, `1.98`) | `3.03` | `3.09` | `0.0094` | `0.0093` | `+0.030` | `0.5261 / 0.0930` |

### 3.3 Missingness Signal Check
- `card_network` / `card_type` missing (`69.9%`): `9.96%` fail vs `13.70%` present (`p = 3.4e-34`) — **expected structural reflection of card vs non-card**.
- `issuer_fail_rate_1h` missing (`25.6%`): `9.36%` fail vs `11.69%` present (`p = 5.6e-13`) — caused by off-peak low traffic (`87.23%` missing at 0–5 IST), when fewer outage windows overlap.
- `customer_past_fail_rate_30d` missing (`12.1%`): `9.34%` fail vs `11.33%` present (`p = 4.4e-6`) — cold-start customers in days 1–30.
- `device_type` missing (`2.9%`): `12.49%` fail vs `11.05%` present (`p = 0.094`) — mild MAR artifact (`10.16%` missing on recurring vs `1.96%` non-recurring).

### 3.4 Validation Permutation Importance (Saved `lr-v0.3.0`)
Top drivers (drop in `val PR-AUC`):
1. `customer_past_fail_rate_30d`: **`+0.11221`** *(dominates — 3.6× larger than #2)*
2. `issuer_fail_rate_1h`: `+0.03143`
3. `attempt_number`: `+0.03000`
4. `customer_past_attempts_30d`: `+0.01821`
5. `payment_method`: `+0.01350`
6. `amount_inr`: `+0.01306`
7. `issuer_bank`: `+0.01234`
8. `is_international`: `+0.00904`
9. `merchant_method_fail_rate_24h`: `+0.00812`
10. `is_recurring`: `+0.00790`

Bottom features (`<= +0.002` or negative): `currency` (`-0.00002`), `card_type` (`-0.00018`), `order_day_of_week` (`-0.00063`).

### 3.5 Collinearity
Only two pairs exceed `|r| >= 0.25`:
- `order_day_of_week ↔ is_weekend`: `r = +0.7911` (expected derived flag)
- `attempt_number ↔ customer_past_fail_rate_30d`: `r = +0.3037` (expected: retries follow recent failures)

---

## 4. Synthetic Generator & Target Generation Audit

1. **Every wired feature actually affects `log_odds`** (`ml/src/data_gen.py:390-483`), and interactions (`upi × >5k`, `wallet × >3k`, `recurring × month-end`, `new_cust × >3k`, `card × mobile`, `netbanking × weekend`) are coded accurately.
2. **Realism gaps in generator logic:**
   - **High amount tail is too thin** (`amount_inr > 10k`: only `379` rows / `0.76%`; `> 15k`: only `101` rows / `0.20%`), so the `+0.50` / `+0.95` amount tiers fire very rarely.
   - **Outage windows use UTC instead of IST** (`data_gen.py:68`), shifting intended daytime/peak outages to `14:30–03:30 IST`.
   - **Weekends are not actually weighted** despite docstring (`data_gen.py:81` vs line `94`).
   - **Retry queue lacks realistic delay & category logic** (`data_gen.py:277-292, 528-549`): FIFO random pop produces `135` retries `< 60s` (`min = 0.0s`) and `137` retries after `invalid_instrument`.
   - **`currency='USD'` is a deterministic subset of `is_international=True`** (`713/713`, `0` domestic USD rows).
   - **Missing `order_day_of_month` / `is_month_end` in `T0_FEATURES`:** Strongly drives `payment_failed` (`17.14%` vs `9.5%`), **but is invisible to T0 models**.

---

## 5. Train / Validation / Test Distribution Shift

| Feature | PSI `tr→va` | PSI `tr→te` | SMD `tr→va` | SMD `tr→te` | Shift Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`customer_past_attempts_30d`** | **`0.2481`** | **`0.2842`** | **`+0.4066`** | **`+0.4318`** | **Severe** (Day 1–30 cold-start warm-up) |
| **`merchant_method_fail_rate_24h`** | **`0.2469`** | `0.0853` | **`-0.4494`** | `+0.1412` | **Severe** (`val` has `0%` month-end!) |
| `customer_tenure_days` | `0.0554` | `0.1261` | `+0.1707` | `+0.2339` | Moderate (expected time drift) |
| `issuer_fail_rate_1h` | `0.0270` | `0.0153` | `-0.1624` | `+0.0952` | Mild (tracks month-end wave) |
| All other numeric/cat/bool | `< 0.02` | `< 0.01` | `< 0.09` | `< 0.06` | Stable |

### Month-End Window Breakdown
| Split | IST Date Window | Month-End Share (`day>=25`) | Overall Fail | Non-Month-End Fail | Month-End Fail | `iss_fail_1h > 0.20` | `m_fail_24h > 0.16` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | Sep 1 – Nov 3 | `20.9%` | `11.30%` | `9.71%` | `17.34%` | `16.24%` | `16.57%` |
| **`val`** | Nov 3 – Nov 16 | **`0.0%`** | **`8.78%`** | `8.78%` | N/A | `11.91%` | `7.50%` |
| **`test`** | Nov 16 – Nov 29 | **`37.3%`** | **`12.38%`** | `9.87%` | `16.61%` | `19.18%` | `17.22%` |

- **Verdict:** The shift is **real chronological seasonality** (not a split bug), **amplified by a 90-day horizon where the 15% val window happened to miss days 25–31 completely**. Notice non-month-end failure rates are remarkably stable across splits (`9.71%`, `8.78%`, `9.87%`).

---

## 6. Failure Category & T1/T2 Lifecycle Analysis

- **Category distribution (failed rows, `n=5,545`):** `insufficient_funds` `28.15%`, `authentication_failed` `16.92%`, `network_timeout` `16.05%`, `issuer_downtime` `13.45%`, `invalid_instrument` `10.05%`, `limit_exceeded` `8.22%`, `risk_or_fraud_block` `3.97%`, `other_unknown` `3.19%`. Consistent across train/val/test (`±2%`).
- **T1/T2 lifecycle integrity:** **`0` violations** (`time_to_recovery_sec <= 48h`, `action_taken_at > attempted_at`, `recovered_amount_inr` matches `amount_inr` when recovered).
- **Critical realism bug (`data_gen.py:499-502`, `schema.py:156-285`):** `ERROR_METADATA` is sampled **without conditioning on `payment_method`**, causing **`1,298 / 5,545` (`23.41%`)** impossible cross-method error descriptions:
  - `UPI/wallet/netbanking` with `credit_limit_exceeded`: `478` (`8.62%`)
  - `Card` with `upi_pin_failed`: `211` (`3.81%`)
  - `UPI` with `expired_card` / `invalid_cvv`: `135` (`2.43%`)
  - `Card` with `psp_unavailable`: `106` (`1.91%`)
  - `Netbanking/wallet` with `invalid_vpa`/`expired_card`/`invalid_cvv`: `103` (`1.86%`)
  - `Card` with `invalid_vpa`: `82` (`1.48%`)
- **T1 Diagnosis Shortcut:** All `16` unique `error_reason` values map **1-to-1** to a single `failure_category`.

---

## 7. Leakage & Artificial Shortcut Findings

- **T0 leakage:** **None found.** Zero overlap between `T0_FEATURES` and banned T1/T2/ID/timestamp columns. Rolling history matches exact recomputation on all `50,000` rows.
- **Shallow tree shortcut check (Val only):** A depth-3 numeric-only decision tree achieves only `val ROC-AUC = 0.6767`, `val PR-AUC = 0.1851` (well below `lr-v0.3.0`'s `0.7471` / `0.2958`) — **no trivial deterministic rule leaks the target**.
- **Minor artificial artifacts:** `currency='USD'` is redundant with `is_international`; `device_type` missingness encodes `is_recurring` (`10.16%` vs `1.96%`).

---

## 8. Root Causes Explaining Limited PR-AUC (`~0.35`)

1. **Irreducible unobserved variance:** `cust_risk_bias ~ N(0, 0.65)` and active `in_outage` (`+2.35` log-odds) are unobserved at T0, plus Bernoulli sampling noise at `~11%` base rate.
2. **Missing `is_month_end` / `order_day_of_month` feature:** A major causal driver (`17.14%` vs `9.5%`) is hidden from T0 models, forcing them to infer it noisily from `merchant_method_fail_rate_24h`.
3. **Sparse `issuer_fail_rate_1h` (`25.6%` missing)** because `50k / 90d` gives low hourly volume per bank (especially overnight).
4. **Thin high-amount tail** (`< 1%` above `₹10,000`) limits the variance explained by amount features.
5. **Cold-start history on Days 1–30** creates high missingness and shifts `customer_past_attempts_30d` across splits.

---

## 9. Prioritized Recommendations (For Future Step — Not Applied Yet)

1. **[Critical — Before T1 Diagnosis]** Condition `ERROR_METADATA` sampling on `payment_method` so cards never get UPI errors and UPI never gets card errors; add ambiguous/unmapped error codes so T1 ML isn't a 1-to-1 dictionary lookup.
2. **[High — Better Chronological Evaluation]** Extend simulation horizon to `120–180` days with a **30-day burn-in period** (discarded before `train`) so **cold-start PSI drops near `0`** and **`val` and `test` each span at least one full month-end cycle**.
3. **[High — Schema Option]** Consider adding `order_day_of_month` (derived from `attempted_at`) as a legitimate T0 calendar feature if month-end balance pressure is modeled.
4. **[Medium — Realism]** Replace FIFO `retry_queue` with timestamp-scheduled retries (delay matched to failure type; stop auto-retrying `invalid_instrument`), fix UTC→IST outage hours, and widen the log-normal amount tail slightly.
5. **[Low — Cleanup]** Add explicit weekend traffic weighting (or fix docstring) and break same-second ties with `ts_prev < ts_ns`.
