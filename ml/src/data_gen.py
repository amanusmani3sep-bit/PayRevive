"""Reproducible synthetic payment dataset generator for PayRevive.

Follows docs/ml_schema.md and docs/ml_dataset_design.md strictly:
- Exact 37-column schema
- Realistic causal relationships (no random independent labels)
- Bank/PSP outage windows and end-of-month balance pressure
- Strictly chronological rolling features using ONLY completed past attempts
- Guardrailed T2 recovery actions and realistic uplift labels
- Chronological train/validation/test split keeping order_id retries together
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schema import (
    ACTION_COSTS_INR,
    CARD_NETWORKS,
    CARD_TYPES,
    COLUMNS,
    DEVICE_TYPES,
    ERROR_METADATA,
    FAILURE_CATEGORIES,
    GUARDRAIL_ALLOWED_ACTIONS,
    ISSUER_BANKS,
    PAYMENT_METHODS,
    RECOVERY_PROB_MATRIX,
    RECOVERY_STRATEGIES,
    RECOVERY_WINDOW_HOURS,
)

IST_OFFSET_HOURS = 5.5
RECOVERY_WINDOW_SEC = RECOVERY_WINDOW_HOURS * 3600


@dataclass(frozen=True)
class GeneratorConfig:
    n_attempts: int = 50_000
    n_customers: int = 5_000
    n_days: int = 90
    seed: int = 42
    start_date_utc: str = "2026-09-01T00:00:00Z"
    target_fail_rate: float = 0.12
    output_dir: Path = Path("ml/data")


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def _build_outage_windows(
    rng: np.random.Generator, start_ts: pd.Timestamp, n_days: int
) -> list[tuple[pd.Timestamp, pd.Timestamp, str, str]]:
    """Create realistic 3-6 hour bank/PSP outage or congestion windows across 90 days."""
    windows: list[tuple[pd.Timestamp, pd.Timestamp, str, str]] = []
    n_outages = max(24, n_days // 2)
    banks = ["SBI", "HDFC", "ICICI", "AXIS", "KOTAK", "OTHER"]
    methods = ["upi", "card", "netbanking"]
    for _ in range(n_outages):
        day_offset = int(rng.integers(1, n_days - 1))
        hour_offset = int(rng.integers(9, 22))
        duration_h = int(rng.integers(3, 7))
        t_start = start_ts + pd.Timedelta(days=day_offset, hours=hour_offset)
        t_end = t_start + pd.Timedelta(hours=duration_h)
        bank = str(rng.choice(banks, p=[0.28, 0.20, 0.16, 0.14, 0.10, 0.12]))
        method = str(rng.choice(methods, p=[0.55, 0.20, 0.25]))
        windows.append((t_start, t_end, bank, method))
    return windows


def _sample_timestamps(
    rng: np.random.Generator, start_ts: pd.Timestamp, n_days: int, n: int
) -> np.ndarray:
    """Sample realistic UTC timestamps weighted toward Indian evening hours & weekends."""
    # Hour weights in IST (peak 18:00-23:00, low 01:00-06:00)
    ist_hour_weights = np.array(
        [
            0.5, 0.3, 0.2, 0.2, 0.25, 0.4,
            0.7, 1.0, 1.3, 1.5, 1.6, 1.6,
            1.7, 1.5, 1.4, 1.5, 1.7, 2.0,
            2.5, 2.9, 3.0, 2.7, 2.0, 1.1,
        ],
        dtype=float,
    )
    ist_hour_weights /= ist_hour_weights.sum()

    days = rng.integers(0, n_days, size=n)
    ist_hours = rng.choice(24, size=n, p=ist_hour_weights)
    minutes = rng.integers(0, 60, size=n)
    seconds = rng.integers(0, 60, size=n)

    # Convert IST local offset back to UTC seconds from start_ts
    total_seconds = (
        days * 86_400
        + ist_hours * 3_600
        + minutes * 60
        + seconds
        - int(IST_OFFSET_HOURS * 3_600)
    )
    total_seconds = np.clip(total_seconds, 0, n_days * 86_400 - 1)
    total_seconds.sort()
    base_ns = start_ts.value
    return base_ns + total_seconds.astype(np.int64) * 1_000_000_000


def _sample_failure_category(
    rng: np.random.Generator,
    payment_method: str,
    amount_inr: float,
    is_recurring: bool,
    is_international: bool,
    in_outage: bool,
    is_month_end: bool,
    attempt_number: int,
) -> str:
    """Sample failure_category conditioned on payment context."""
    weights = {
        "insufficient_funds": 0.25,
        "issuer_downtime": 0.14,
        "network_timeout": 0.18,
        "authentication_failed": 0.17,
        "risk_or_fraud_block": 0.04,
        "invalid_instrument": 0.09,
        "limit_exceeded": 0.09,
        "other_unknown": 0.04,
    }

    if in_outage:
        weights["issuer_downtime"] += 0.55
        weights["network_timeout"] += 0.15
    if is_month_end:
        weights["insufficient_funds"] += 0.20
    if is_recurring:
        weights["insufficient_funds"] += 0.22
        weights["invalid_instrument"] += 0.10
        weights["authentication_failed"] -= 0.10
    if amount_inr >= 10_000:
        weights["limit_exceeded"] += 0.20
        weights["risk_or_fraud_block"] += 0.05
    if is_international:
        weights["risk_or_fraud_block"] += 0.12
        weights["authentication_failed"] += 0.08
    if payment_method == "upi":
        weights["network_timeout"] += 0.06
        weights["authentication_failed"] += 0.04
    elif payment_method == "card":
        weights["authentication_failed"] += 0.06
        weights["invalid_instrument"] += 0.04
    elif payment_method == "netbanking":
        weights["issuer_downtime"] += 0.08
    elif payment_method == "wallet":
        weights["insufficient_funds"] += 0.14
        weights["limit_exceeded"] += 0.08
    if attempt_number >= 2:
        weights["insufficient_funds"] += 0.08
        weights["limit_exceeded"] += 0.06

    probs = np.array([max(0.005, weights[c]) for c in FAILURE_CATEGORIES], dtype=float)
    probs /= probs.sum()
    return str(rng.choice(FAILURE_CATEGORIES, p=probs))


def _sample_recovery_action_and_outcome(
    rng: np.random.Generator,
    failure_category: str,
    amount_inr: float,
    attempted_at: pd.Timestamp,
    is_recurring: bool,
) -> tuple[str, pd.Timestamp, float, int, float, int | None]:
    """Simulate a realistic guardrailed T2 recovery decision and outcome."""
    allowed = GUARDRAIL_ALLOWED_ACTIONS.get(failure_category, RECOVERY_STRATEGIES)
    # Mix of heuristic preference + exploration so offline bandit eval has arm coverage
    probs = np.array([1.0 for _ in allowed], dtype=float)
    for idx, action in enumerate(allowed):
        base_p = RECOVERY_PROB_MATRIX[failure_category][action]
        probs[idx] = 0.20 + base_p
    probs /= probs.sum()
    action = str(rng.choice(allowed, p=probs))

    # Action start delay in seconds after failure
    delay_ranges: dict[str, tuple[int, int]] = {
        "immediate_retry": (30, 120),
        "delayed_retry_30m": (1_500, 2_400),
        "delayed_retry_24h": (79_200, 93_600),
        "payment_link_whatsapp": (120, 900),
        "email_reminder_link": (300, 1_800),
        "suggest_alternate_method": (15, 180),
        "no_action_manual_review": (60, 600),
    }
    lo, hi = delay_ranges[action]
    action_delay_sec = int(rng.integers(lo, hi))
    action_taken_at = attempted_at + pd.Timedelta(seconds=action_delay_sec)

    cost = ACTION_COSTS_INR[action]
    rec_prob = RECOVERY_PROB_MATRIX[failure_category][action]

    # Small realistic modifiers
    if is_recurring and action in ("delayed_retry_24h", "delayed_retry_30m"):
        rec_prob = min(0.92, rec_prob + 0.05)
    if amount_inr > 15_000:
        rec_prob = max(0.0, rec_prob - 0.06)

    recovered = int(rng.random() < rec_prob)
    if recovered == 1:
        recovered_amount = round(amount_inr, 2)
        extra_sec = int(rng.integers(20, 3_600))
        time_to_recovery = min(action_delay_sec + extra_sec, RECOVERY_WINDOW_SEC)
    else:
        recovered_amount = 0.0
        time_to_recovery = None

    return action, action_taken_at, cost, recovered, recovered_amount, time_to_recovery


def generate_dataset(config: GeneratorConfig | None = None) -> pd.DataFrame:
    """Generate the full 37-column PayRevive synthetic payment dataset."""
    cfg = config or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)
    start_ts = pd.Timestamp(cfg.start_date_utc)

    # 1. Customer population with latent reliability risk
    cust_ids = [f"cust_{i:05d}" for i in range(1, cfg.n_customers + 1)]
    cust_signup_days_ago = rng.integers(0, 730, size=cfg.n_customers)
    # Latent log-odds bias: most customers reliable, ~15% higher risk
    cust_risk_bias = rng.normal(loc=0.0, scale=0.65, size=cfg.n_customers)
    cust_pref_method = rng.choice(
        PAYMENT_METHODS, size=cfg.n_customers, p=[0.30, 0.50, 0.12, 0.08]
    )

    # 2. Bank/PSP outage windows
    outage_windows = _build_outage_windows(rng, start_ts, cfg.n_days)

    # Build lookup index of outage windows per (bank, method)
    outage_map: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for t_s, t_e, bank, method in outage_windows:
        key = (bank, method)
        outage_map.setdefault(key, []).append((t_s.value, t_e.value))

    # 3. Generate chronological attempt timestamps
    timestamps_ns = _sample_timestamps(rng, start_ts, cfg.n_days, cfg.n_attempts)

    # Assign orders (~18% of attempts are retries linked to an earlier failed order)
    # Track rolling state strictly over COMPLETED past attempts only.
    cust_history: dict[int, deque[tuple[int, int]]] = {}  # cust_idx -> deque[(ts_ns, failed)]
    method_history: dict[str, deque[tuple[int, int]]] = {}  # method -> deque[(ts_ns, failed)]
    issuer_history: dict[str, deque[tuple[int, int]]] = {}  # issuer -> deque[(ts_ns, failed)]
    retry_queue: deque[tuple[int, int, str, int, float, str, str | None, str | None, str | None, bool, bool, str | None]] = deque()

    ns_30d = 30 * 86_400 * 1_000_000_000
    ns_24h = 24 * 3_600 * 1_000_000_000
    ns_1h = 3_600 * 1_000_000_000

    # Calibrated intercept to land near ~12-13% overall failure rate
    intercept = -3.35

    rows: list[dict[str, Any]] = []
    next_order_num = 1

    # Running sums for O(1) rolling stats
    cust_fail_sum: dict[int, int] = {}
    method_fail_sum: dict[str, int] = {}
    issuer_fail_sum: dict[str, int] = {}

    for idx in range(cfg.n_attempts):
        ts_ns = int(timestamps_ns[idx])
        ts_utc = pd.Timestamp(ts_ns, unit="ns", tz="UTC")
        ts_ist = ts_utc + pd.Timedelta(hours=IST_OFFSET_HOURS)

        # Decide whether this row is a retry of a recent failed order
        use_retry = bool(retry_queue) and (rng.random() < 0.22)
        if use_retry:
            (
                cust_idx,
                order_num,
                payment_method,
                attempt_number,
                amount_inr,
                currency,
                card_network,
                card_type,
                issuer_bank,
                is_international,
                is_recurring,
                device_type,
            ) = retry_queue.popleft()
        else:
            cust_idx = int(rng.integers(0, cfg.n_customers))
            order_num = next_order_num
            next_order_num += 1
            attempt_number = 1

            # 80% stick with preferred method, 20% pick another
            if rng.random() < 0.80:
                payment_method = str(cust_pref_method[cust_idx])
            else:
                payment_method = str(
                    rng.choice(PAYMENT_METHODS, p=[0.30, 0.50, 0.12, 0.08])
                )

            # Log-normal amount skewed toward INR 200 - 3,000, tail up to 50,000
            raw_amt = float(rng.lognormal(mean=6.9, sigma=0.95))
            amount_inr = round(float(np.clip(raw_amt, 49.0, 75_000.0)), 2)
            is_international = bool(rng.random() < (0.09 if payment_method == "card" else 0.005))
            currency = "USD" if (is_international and rng.random() < 0.45) else "INR"
            is_recurring = bool(rng.random() < (0.18 if payment_method == "card" else 0.08))

            if payment_method == "card":
                card_network = str(
                    rng.choice(CARD_NETWORKS, p=[0.44, 0.34, 0.16, 0.04, 0.02])
                )
                card_type = str(rng.choice(CARD_TYPES, p=[0.45, 0.48, 0.07]))
            else:
                card_network = None
                card_type = None

            # Realistic ~5% operational null for issuer_bank
            if rng.random() < 0.05:
                issuer_bank = None
            else:
                issuer_bank = str(
                    rng.choice(ISSUER_BANKS, p=[0.26, 0.21, 0.22, 0.13, 0.10, 0.08])
                )

            # Realistic ~3% operational null for device_type (higher for recurring)
            null_device_p = 0.10 if is_recurring else 0.02
            if rng.random() < null_device_p:
                device_type = None
            else:
                device_type = str(
                    rng.choice(DEVICE_TYPES, p=[0.66, 0.28, 0.06])
                )

        # Derived calendar features (IST)
        order_hour = int(ts_ist.hour)
        order_day_of_week = int(ts_ist.day_of_week)
        is_weekend = bool(order_day_of_week >= 5)
        days_since_start = (ts_utc - start_ts).days
        customer_tenure_days = int(cust_signup_days_ago[cust_idx] + max(0, days_since_start))
        is_month_end = bool(ts_ist.day >= 25)

        # Prune & read strictly PAST completed history (ts_prev < ts_ns)
        c_hist = cust_history.setdefault(cust_idx, deque())
        while c_hist and (ts_ns - c_hist[0][0] > ns_30d):
            _, old_f = c_hist.popleft()
            cust_fail_sum[cust_idx] = cust_fail_sum.get(cust_idx, 0) - old_f
        past_attempts_30d = len(c_hist)
        past_fail_rate_30d: float | None = (
            round(cust_fail_sum.get(cust_idx, 0) / past_attempts_30d, 4)
            if past_attempts_30d > 0
            else None
        )

        m_hist = method_history.setdefault(payment_method, deque())
        while m_hist and (ts_ns - m_hist[0][0] > ns_24h):
            _, old_f = m_hist.popleft()
            method_fail_sum[payment_method] = method_fail_sum.get(payment_method, 0) - old_f
        merchant_method_fail_rate_24h: float | None = (
            round(method_fail_sum.get(payment_method, 0) / len(m_hist), 4)
            if len(m_hist) >= 5
            else None
        )

        issuer_fail_rate_1h: float | None = None
        if issuer_bank is not None:
            i_hist = issuer_history.setdefault(issuer_bank, deque())
            while i_hist and (ts_ns - i_hist[0][0] > ns_1h):
                _, old_f = i_hist.popleft()
                issuer_fail_sum[issuer_bank] = issuer_fail_sum.get(issuer_bank, 0) - old_f
            if len(i_hist) >= 3:
                issuer_fail_rate_1h = round(
                    issuer_fail_sum.get(issuer_bank, 0) / len(i_hist), 4
                )

        # Check active bank/PSP outage window
        in_outage = False
        if issuer_bank is not None:
            for w_s, w_e in outage_map.get((issuer_bank, payment_method), []):
                if w_s <= ts_ns <= w_e:
                    in_outage = True
                    break

        # Causal failure probability (log-odds) with realistic main effects + interactions
        log_odds = intercept + float(cust_risk_bias[cust_idx])

        # Base payment rail reliability
        log_odds += {"upi": 0.15, "card": 0.05, "netbanking": 0.55, "wallet": -0.25}[
            payment_method
        ]

        # Issuer bank baseline stability
        if issuer_bank is not None:
            log_odds += {
                "HDFC": -0.20,
                "ICICI": -0.10,
                "KOTAK": 0.00,
                "AXIS": 0.18,
                "SBI": 0.35,
                "OTHER": 0.45,
            }[issuer_bank]

        # Card network & card subtype effects (realistic 3DS / prepaid decline patterns)
        if payment_method == "card":
            if card_network == "rupay":
                log_odds += 0.35
            elif card_network == "amex":
                log_odds += 0.28
            elif card_network == "other":
                log_odds += 0.30
            if card_type == "prepaid":
                log_odds += 0.65
            elif card_type == "debit":
                log_odds += 0.20

        # Smooth amount risk + rail interactions (e.g., UPI/wallet high-value limits)
        if amount_inr > 15_000:
            log_odds += 0.95
        elif amount_inr > 6_000:
            log_odds += 0.50
        elif amount_inr > 2_500:
            log_odds += 0.20
        if payment_method == "upi" and amount_inr > 5_000:
            log_odds += 0.70
        if payment_method == "wallet" and amount_inr > 3_000:
            log_odds += 0.85

        # International & recurring risks
        if is_international:
            log_odds += 1.05
            if amount_inr > 5_000:
                log_odds += 0.55
        if is_recurring:
            log_odds += 0.45
            if is_month_end:
                log_odds += 0.65

        # New customer friction (tenure < 30d + higher amount)
        if customer_tenure_days < 30:
            log_odds += 0.35
            if amount_inr > 3_000:
                log_odds += 0.50
        elif customer_tenure_days > 365:
            log_odds -= 0.18

        # Retry escalation (repeated failures carry strong persistence)
        if attempt_number >= 2:
            log_odds += 0.85 * (attempt_number - 1)

        # Device friction (mobile OTP/3DS drop-offs on cards)
        if device_type == "mobile" and payment_method == "card":
            log_odds += 0.25
        elif device_type == "desktop" and payment_method == "card":
            log_odds -= 0.12

        # Temporal effects: evening bank congestion, weekend slightly lower bank support
        if 19 <= order_hour <= 22:
            log_odds += 0.40 if payment_method in ("upi", "netbanking") else 0.18
        elif 1 <= order_hour <= 5:
            log_odds += 0.30
        if is_weekend and payment_method == "netbanking":
            log_odds += 0.28
        if is_month_end:
            log_odds += 0.30

        # Active bank/PSP outage window (strong realistic spike, still noisy)
        if in_outage:
            log_odds += 2.35

        # Strictly past behavioral & outage rolling signals
        if past_fail_rate_30d is not None and past_attempts_30d >= 2:
            log_odds += 1.35 * (past_fail_rate_30d - 0.12)
        if issuer_fail_rate_1h is not None and issuer_fail_rate_1h > 0.20:
            log_odds += 0.85
        if merchant_method_fail_rate_24h is not None and merchant_method_fail_rate_24h > 0.16:
            log_odds += 0.45

        fail_prob = float(np.clip(_sigmoid(log_odds), 0.01, 0.92))
        payment_failed = int(rng.random() < fail_prob)
        gateway_status = "failed" if payment_failed == 1 else "captured"

        # T1 & T2 fields
        if payment_failed == 1:
            failure_category = _sample_failure_category(
                rng,
                payment_method=payment_method,
                amount_inr=amount_inr,
                is_recurring=is_recurring,
                is_international=is_international,
                in_outage=in_outage,
                is_month_end=is_month_end,
                attempt_number=attempt_number,
            )
            err_choices = ERROR_METADATA[failure_category]
            error_code, error_source, error_step, error_reason, error_description = (
                err_choices[int(rng.integers(0, len(err_choices)))]
            )

            # Latency: higher for timeouts/downtime, ~2% operational null
            if rng.random() < 0.02:
                gateway_latency_ms: int | None = None
            elif failure_category in ("network_timeout", "issuer_downtime"):
                gateway_latency_ms = int(rng.integers(4_000, 18_000))
            else:
                gateway_latency_ms = int(rng.integers(450, 3_500))

            (
                recovery_strategy,
                action_taken_at,
                action_cost_inr,
                recovered,
                recovered_amount_inr,
                time_to_recovery_sec,
            ) = _sample_recovery_action_and_outcome(
                rng,
                failure_category=failure_category,
                amount_inr=amount_inr,
                attempted_at=ts_utc,
                is_recurring=is_recurring,
            )

            # Queue occasional retries (same order_id) up to attempt 3
            if (
                attempt_number < 3
                and failure_category not in ("risk_or_fraud_block",)
                and len(retry_queue) < 200
                and rng.random() < 0.25
            ):
                retry_queue.append(
                    (
                        cust_idx,
                        order_num,
                        payment_method,
                        attempt_number + 1,
                        amount_inr,
                        currency,
                        card_network,
                        card_type,
                        issuer_bank,
                        is_international,
                        is_recurring,
                        device_type,
                    )
                )
        else:
            failure_category = None
            error_code = None
            error_source = None
            error_step = None
            error_reason = None
            error_description = None
            gateway_latency_ms = (
                None if rng.random() < 0.01 else int(rng.integers(250, 2_200))
            )
            recovery_strategy = None
            action_taken_at = pd.NaT
            action_cost_inr = None
            recovered = None
            recovered_amount_inr = None
            time_to_recovery_sec = None

        rows.append(
            {
                "payment_id": f"pay_{idx + 1:06d}",
                "order_id": f"ord_{order_num:06d}",
                "customer_id": cust_ids[cust_idx],
                "attempted_at": ts_utc,
                "amount_inr": amount_inr,
                "currency": currency,
                "payment_method": payment_method,
                "card_network": card_network,
                "card_type": card_type,
                "issuer_bank": issuer_bank,
                "is_international": is_international,
                "is_recurring": is_recurring,
                "attempt_number": attempt_number,
                "order_hour": order_hour,
                "order_day_of_week": order_day_of_week,
                "is_weekend": is_weekend,
                "device_type": device_type,
                "customer_tenure_days": customer_tenure_days,
                "customer_past_attempts_30d": past_attempts_30d,
                "customer_past_fail_rate_30d": past_fail_rate_30d,
                "merchant_method_fail_rate_24h": merchant_method_fail_rate_24h,
                "issuer_fail_rate_1h": issuer_fail_rate_1h,
                "gateway_status": gateway_status,
                "payment_failed": payment_failed,
                "error_code": error_code,
                "error_source": error_source,
                "error_step": error_step,
                "error_reason": error_reason,
                "error_description": error_description,
                "gateway_latency_ms": gateway_latency_ms,
                "failure_category": failure_category,
                "recovery_strategy": recovery_strategy,
                "action_taken_at": action_taken_at,
                "action_cost_inr": action_cost_inr,
                "recovered": recovered,
                "recovered_amount_inr": recovered_amount_inr,
                "time_to_recovery_sec": time_to_recovery_sec,
            }
        )

        # Update completed history AFTER appending this row (strictly past for future rows)
        c_hist.append((ts_ns, payment_failed))
        cust_fail_sum[cust_idx] = cust_fail_sum.get(cust_idx, 0) + payment_failed

        m_hist.append((ts_ns, payment_failed))
        method_fail_sum[payment_method] = (
            method_fail_sum.get(payment_method, 0) + payment_failed
        )

        if issuer_bank is not None:
            i_hist = issuer_history.setdefault(issuer_bank, deque())
            i_hist.append((ts_ns, payment_failed))
            issuer_fail_sum[issuer_bank] = (
                issuer_fail_sum.get(issuer_bank, 0) + payment_failed
            )

    df = pd.DataFrame(rows, columns=COLUMNS)
    df = _apply_dtypes(df)
    return df


def _apply_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Apply canonical Pandas dtypes matching docs/ml_dataset_design.md."""
    df["payment_id"] = df["payment_id"].astype("string")
    df["order_id"] = df["order_id"].astype("string")
    df["customer_id"] = df["customer_id"].astype("string")
    df["attempted_at"] = pd.to_datetime(df["attempted_at"], utc=True)

    df["amount_inr"] = df["amount_inr"].astype("float64")
    df["currency"] = df["currency"].astype("category")
    df["payment_method"] = df["payment_method"].astype("category")
    df["card_network"] = df["card_network"].astype("category")
    df["card_type"] = df["card_type"].astype("category")
    df["issuer_bank"] = df["issuer_bank"].astype("category")
    df["is_international"] = df["is_international"].astype("bool")
    df["is_recurring"] = df["is_recurring"].astype("bool")
    df["attempt_number"] = df["attempt_number"].astype("int16")
    df["order_hour"] = df["order_hour"].astype("int8")
    df["order_day_of_week"] = df["order_day_of_week"].astype("int8")
    df["is_weekend"] = df["is_weekend"].astype("bool")
    df["device_type"] = df["device_type"].astype("category")
    df["customer_tenure_days"] = df["customer_tenure_days"].astype("int32")
    df["customer_past_attempts_30d"] = df["customer_past_attempts_30d"].astype("int32")
    df["customer_past_fail_rate_30d"] = df["customer_past_fail_rate_30d"].astype("float32")
    df["merchant_method_fail_rate_24h"] = df["merchant_method_fail_rate_24h"].astype(
        "float32"
    )
    df["issuer_fail_rate_1h"] = df["issuer_fail_rate_1h"].astype("float32")

    df["gateway_status"] = df["gateway_status"].astype("category")
    df["payment_failed"] = df["payment_failed"].astype("int8")
    df["error_code"] = df["error_code"].astype("category")
    df["error_source"] = df["error_source"].astype("category")
    df["error_step"] = df["error_step"].astype("category")
    df["error_reason"] = df["error_reason"].astype("category")
    df["error_description"] = df["error_description"].astype("string")
    df["gateway_latency_ms"] = df["gateway_latency_ms"].astype("Int32")
    df["failure_category"] = df["failure_category"].astype("category")

    df["recovery_strategy"] = df["recovery_strategy"].astype("category")
    df["action_taken_at"] = pd.to_datetime(df["action_taken_at"], utc=True)
    df["action_cost_inr"] = df["action_cost_inr"].astype("float32")
    df["recovered"] = df["recovered"].astype("Int8")
    df["recovered_amount_inr"] = df["recovered_amount_inr"].astype("float64")
    df["time_to_recovery_sec"] = df["time_to_recovery_sec"].astype("Int32")
    return df


def chronological_order_grouped_split(
    df: pd.DataFrame, train_ratio: float = 0.70, val_ratio: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically by each order's first attempt timestamp.

    Guarantees:
    - No retries of the same order_id cross split boundaries
    - Strict temporal ordering across order cohorts (Train <= Val <= Test)
    """
    order_first_ts = df.groupby("order_id", observed=True)["attempted_at"].min()
    order_sorted = order_first_ts.sort_values(kind="mergesort")

    n_orders = len(order_sorted)
    train_end = int(n_orders * train_ratio)
    val_end = int(n_orders * (train_ratio + val_ratio))

    train_orders = set(order_sorted.index[:train_end])
    val_orders = set(order_sorted.index[train_end:val_end])
    test_orders = set(order_sorted.index[val_end:])

    train_df = df[df["order_id"].isin(train_orders)].sort_values("attempted_at").reset_index(drop=True)
    val_df = df[df["order_id"].isin(val_orders)].sort_values("attempted_at").reset_index(drop=True)
    test_df = df[df["order_id"].isin(test_orders)].sort_values("attempted_at").reset_index(drop=True)
    return train_df, val_df, test_df


def save_outputs(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save Parquet datasets and a small inspectable CSV sample."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_dir / "payments_full.parquet", index=False)
    train_df.to_parquet(output_dir / "train.parquet", index=False)
    val_df.to_parquet(output_dir / "val.parquet", index=False)
    test_df.to_parquet(output_dir / "test.parquet", index=False)
    df.head(100).to_csv(output_dir / "sample_payments_100.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate PayRevive synthetic dataset.")
    parser.add_argument("--n-attempts", type=int, default=50_000)
    parser.add_argument("--n-customers", type=int, default=5_000)
    parser.add_argument("--n-days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("ml/data"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = GeneratorConfig(
        n_attempts=args.n_attempts,
        n_customers=args.n_customers,
        n_days=args.n_days,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(f"Generating {cfg.n_attempts:,} payment attempts (seed={cfg.seed})...")
    df = generate_dataset(cfg)
    train_df, val_df, test_df = chronological_order_grouped_split(df)
    save_outputs(df, train_df, val_df, test_df, cfg.output_dir)

    fail_rate = df["payment_failed"].mean() * 100
    print(f"Saved dataset to {cfg.output_dir}")
    print(f"Total rows: {len(df):,} | Columns: {df.shape[1]}")
    print(f"Failure rate: {fail_rate:.2f}% ({int(df['payment_failed'].sum()):,} failed)")
    print(
        f"Splits (order-grouped chronological): "
        f"train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}"
    )


if __name__ == "__main__":
    main()
