"""PayRevive Synthetic Payment Dataset Generator v0.4.

Fixes every issue identified in ml/reports/dataset_deep_audit.md:
1. Adds valid T0 calendar features: day_of_month, is_month_end, days_until_month_end.
2. 30-day historical warm-up burn-in discarded before observation start (removes Day 1-30 cold-start PSI shift).
3. 150-day observation window split 90d / 30d / 30d (every split covers full month-end cycles!).
4. Explicit IST -> UTC outage window generation (10:00-23:00 IST, 3-6h realistic outages).
5. Diverse realistic amount distribution (~5-7% above INR 10,000, no absurd extremes).
6. Rail-compatible T1 error metadata with overlapping error_reason values (no 1-to-1 lookup).
7. Timestamp-scheduled retries via min-heap (>= 120s delay, no auto-retry on risk_or_fraud_block or invalid_instrument).
8. Actual weekend traffic weighting (1.25x) & strict ts_prev < ts_ns rolling updates (no same-sec tie leakage).
"""

from __future__ import annotations

import argparse
import calendar
import heapq
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schema_v04 import (
    ACTION_COSTS_INR,
    CARD_NETWORKS,
    CARD_TYPES,
    COLUMNS_V04,
    DEVICE_TYPES,
    ERROR_METADATA_BY_METHOD,
    FAILURE_CATEGORIES,
    GUARDRAIL_ALLOWED_ACTIONS,
    ISSUER_BANKS,
    PAYMENT_METHODS,
    RECOVERY_PROB_MATRIX,
    RECOVERY_STRATEGIES,
    RECOVERY_WINDOW_HOURS,
)

# Explicit timezone documentation:
# All timestamps stored in UTC; calendar & outage features are defined in IST (UTC+05:30).
IST_OFFSET = pd.Timedelta(hours=5, minutes=30)
IST_OFFSET_SEC = int(IST_OFFSET.total_seconds())
RECOVERY_WINDOW_SEC = RECOVERY_WINDOW_HOURS * 3600


@dataclass(frozen=True)
class GeneratorConfigV04:
    warmup_days: int = 30
    warmup_attempts: int = 15_000
    obs_days: int = 150  # 90d train / 30d val / 30d test
    obs_attempts: int = 75_000  # ~500 attempts/day (matches v0.3 density)
    n_customers: int = 5_000
    seed: int = 42
    # Observation window starts Sep 1, 2026 UTC; warm-up covers Aug 2 -> Aug 31, 2026
    obs_start_utc: str = "2026-09-01T00:00:00Z"
    output_dir: Path = Path("ml/data/v04")


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _build_outage_windows_ist(
    rng: np.random.Generator, sim_start_utc: pd.Timestamp, total_days: int
) -> list[tuple[int, int, str, str]]:
    """Create realistic 3-6h bank/PSP outages defined in IST business/peak hours (10:00-23:00 IST)."""
    windows: list[tuple[int, int, str, str]] = []
    n_outages = max(30, total_days // 2)  # ~1 outage every 2 days across all banks/rails
    banks = ["SBI", "HDFC", "ICICI", "AXIS", "KOTAK", "OTHER"]
    methods = ["upi", "card", "netbanking"]
    for _ in range(n_outages):
        day_offset = int(rng.integers(1, total_days - 1))
        ist_start_hour = int(rng.integers(10, 22))
        duration_h = int(rng.integers(3, 7))
        # Build IST timestamp, then convert cleanly to UTC by subtracting +05:30
        base_ist_date = (sim_start_utc + IST_OFFSET).normalize() + pd.Timedelta(days=day_offset)
        t_start_ist = base_ist_date + pd.Timedelta(hours=ist_start_hour)
        t_start_utc = t_start_ist - IST_OFFSET
        t_end_utc = t_start_utc + pd.Timedelta(hours=duration_h)
        bank = str(rng.choice(banks, p=[0.28, 0.20, 0.16, 0.14, 0.10, 0.12]))
        method = str(rng.choice(methods, p=[0.55, 0.20, 0.25]))
        windows.append((t_start_utc.value, t_end_utc.value, bank, method))
    return windows


def _sample_timestamps(
    rng: np.random.Generator, start_utc: pd.Timestamp, n_days: int, n: int
) -> np.ndarray:
    """Sample UTC timestamps weighted toward Indian evening hours & weekends (1.25x)."""
    # Day weights in IST (weekends 1.25x heavier than weekdays)
    day_weights = np.ones(n_days, dtype=float)
    base_ist = start_utc + IST_OFFSET
    for d in range(n_days):
        if (base_ist + pd.Timedelta(days=d)).day_of_week >= 5:
            day_weights[d] = 1.25
    day_weights /= day_weights.sum()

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

    days = rng.choice(n_days, size=n, p=day_weights)
    ist_hours = rng.choice(24, size=n, p=ist_hour_weights)
    minutes = rng.integers(0, 60, size=n)
    seconds = rng.integers(0, 60, size=n)

    total_seconds = (
        days * 86_400 + ist_hours * 3_600 + minutes * 60 + seconds - IST_OFFSET_SEC
    )
    total_seconds = np.clip(total_seconds, 0, n_days * 86_400 - 1)
    total_seconds.sort()
    return start_utc.value + total_seconds.astype(np.int64) * 1_000_000_000


def _sample_amount_inr(rng: np.random.Generator) -> float:
    """Realistic merchant mixture: standard orders + ~10% high-ticket orders."""
    if rng.random() < 0.10:
        raw = float(rng.lognormal(mean=9.35, sigma=0.55))  # ~INR 5k - 28k
    else:
        raw = float(rng.lognormal(mean=6.95, sigma=0.88))  # ~INR 300 - 4k
    return round(float(np.clip(raw, 49.0, 75_000.0)), 2)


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
        weights["limit_exceeded"] += 0.22
        weights["risk_or_fraud_block"] += 0.06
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


def _sample_error_metadata(
    rng: np.random.Generator, failure_category: str, payment_method: str
) -> tuple[str, str, str, str, str]:
    """Sample rail-compatible error metadata (overlapping error_reasons allowed)."""
    choices = ERROR_METADATA_BY_METHOD[(failure_category, payment_method)]
    # Weight specific reason slightly higher than shared/ambiguous reasons (~60% specific)
    if len(choices) == 1:
        return choices[0]
    w = np.array([0.60 if i == 0 else 0.40 / (len(choices) - 1) for i in range(len(choices))])
    return choices[int(rng.choice(len(choices), p=w))]


def _sample_recovery_action_and_outcome(
    rng: np.random.Generator,
    failure_category: str,
    amount_inr: float,
    attempted_at: pd.Timestamp,
    is_recurring: bool,
) -> tuple[str, pd.Timestamp, float, int, float, int | None]:
    allowed = GUARDRAIL_ALLOWED_ACTIONS.get(failure_category, RECOVERY_STRATEGIES)
    probs = np.array([0.20 + RECOVERY_PROB_MATRIX[failure_category][a] for a in allowed])
    probs /= probs.sum()
    action = str(rng.choice(allowed, p=probs))

    delay_ranges: dict[str, tuple[int, int]] = {
        "immediate_retry": (60, 180),
        "delayed_retry_30m": (1_500, 2_400),
        "delayed_retry_24h": (79_200, 93_600),
        "payment_link_whatsapp": (120, 900),
        "email_reminder_link": (300, 1_800),
        "suggest_alternate_method": (30, 180),
        "no_action_manual_review": (60, 600),
    }
    lo, hi = delay_ranges[action]
    action_delay_sec = int(rng.integers(lo, hi))
    action_taken_at = attempted_at + pd.Timedelta(seconds=action_delay_sec)

    cost = ACTION_COSTS_INR[action]
    rec_prob = RECOVERY_PROB_MATRIX[failure_category][action]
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


def _retry_delay_seconds(rng: np.random.Generator, failure_category: str) -> int:
    """Realistic retry scheduling delays (always >= 120s)."""
    if failure_category == "network_timeout":
        return int(rng.integers(120, 600))
    if failure_category == "issuer_downtime":
        return int(rng.integers(1_800, 5_400))
    if failure_category in ("insufficient_funds", "limit_exceeded"):
        return int(rng.integers(3_600, 86_400))
    return int(rng.integers(300, 3_600))


def generate_dataset_v04(config: GeneratorConfigV04 | None = None) -> pd.DataFrame:
    """Generate the 40-column PayRevive v0.4 dataset (post warm-up burn-in only)."""
    cfg = config or GeneratorConfigV04()
    rng = np.random.default_rng(cfg.seed)

    obs_start_utc = pd.Timestamp(cfg.obs_start_utc)
    sim_start_utc = obs_start_utc - pd.Timedelta(days=cfg.warmup_days)
    total_days = cfg.warmup_days + cfg.obs_days

    # Customer population (latent risk + signup age measured relative to sim_start)
    cust_ids = [f"cust_{i:05d}" for i in range(1, cfg.n_customers + 1)]
    cust_signup_days_ago = rng.integers(0, 730, size=cfg.n_customers)
    cust_risk_bias = rng.normal(loc=0.0, scale=0.60, size=cfg.n_customers)
    cust_pref_method = rng.choice(
        PAYMENT_METHODS, size=cfg.n_customers, p=[0.30, 0.50, 0.12, 0.08]
    )

    # IST-aligned bank/PSP outage windows covering warm-up + observation window
    outage_windows = _build_outage_windows_ist(rng, sim_start_utc, total_days)
    outage_map: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for t_s, t_e, bank, method in outage_windows:
        outage_map.setdefault((bank, method), []).append((t_s, t_e))

    # Sample fresh attempt timestamps for warm-up and observation segments
    ts_warmup = _sample_timestamps(rng, sim_start_utc, cfg.warmup_days, cfg.warmup_attempts)
    ts_obs = _sample_timestamps(rng, obs_start_utc, cfg.obs_days, cfg.obs_attempts)
    all_fresh_ts = np.concatenate([ts_warmup, ts_obs])
    obs_start_ns = obs_start_utc.value

    # Priority queue (min-heap) of scheduled retries: (scheduled_ts_ns, seq, payload)
    retry_heap: list[tuple[int, int, tuple[Any, ...]]] = []
    retry_seq = 0
    fresh_idx = 0

    # Strict ts_prev < ts_ns rolling histories (buffered until timestamp advances!)
    cust_history: dict[int, deque[tuple[int, int]]] = {}
    method_history: dict[str, deque[tuple[int, int]]] = {}
    issuer_history: dict[str, deque[tuple[int, int]]] = {}
    cust_fail_sum: dict[int, int] = {}
    method_fail_sum: dict[str, int] = {}
    issuer_fail_sum: dict[str, int] = {}
    pending_history: list[tuple[int, int, str, str | None, int]] = []
    last_ts_ns = -1

    ns_30d = 30 * 86_400 * 1_000_000_000
    ns_24h = 24 * 3_600 * 1_000_000_000
    ns_1h = 3_600 * 1_000_000_000

    # Calibrated intercept targeting ~11-12% observed failure rate
    intercept = -3.38
    obs_rows: list[dict[str, Any]] = []
    next_order_num = 1
    obs_payment_num = 1
    sim_end_ns = (obs_start_utc + pd.Timedelta(days=cfg.obs_days)).value

    def _flush_pending(current_ts_ns: int) -> None:
        nonlocal pending_history
        if not pending_history:
            return
        keep: list[tuple[int, int, str, str | None, int]] = []
        for p_ts, p_cust, p_method, p_issuer, p_failed in pending_history:
            if p_ts < current_ts_ns:
                ch = cust_history.setdefault(p_cust, deque())
                ch.append((p_ts, p_failed))
                cust_fail_sum[p_cust] = cust_fail_sum.get(p_cust, 0) + p_failed

                mh = method_history.setdefault(p_method, deque())
                mh.append((p_ts, p_failed))
                method_fail_sum[p_method] = method_fail_sum.get(p_method, 0) + p_failed

                if p_issuer is not None:
                    ih = issuer_history.setdefault(p_issuer, deque())
                    ih.append((p_ts, p_failed))
                    issuer_fail_sum[p_issuer] = issuer_fail_sum.get(p_issuer, 0) + p_failed
            else:
                keep.append((p_ts, p_cust, p_method, p_issuer, p_failed))
        pending_history = keep

    while fresh_idx < len(all_fresh_ts) or (retry_heap and retry_heap[0][0] < sim_end_ns):
        next_fresh_ts = int(all_fresh_ts[fresh_idx]) if fresh_idx < len(all_fresh_ts) else sim_end_ns + 1
        next_retry_ts = retry_heap[0][0] if retry_heap else sim_end_ns + 1

        if next_retry_ts <= next_fresh_ts and next_retry_ts < sim_end_ns:
            ts_ns, _, payload = heapq.heappop(retry_heap)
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
            ) = payload
        else:
            if fresh_idx >= len(all_fresh_ts):
                break
            ts_ns = next_fresh_ts
            fresh_idx += 1
            cust_idx = int(rng.integers(0, cfg.n_customers))
            order_num = next_order_num
            next_order_num += 1
            attempt_number = 1

            if rng.random() < 0.80:
                payment_method = str(cust_pref_method[cust_idx])
            else:
                payment_method = str(rng.choice(PAYMENT_METHODS, p=[0.30, 0.50, 0.12, 0.08]))

            amount_inr = _sample_amount_inr(rng)
            is_international = bool(
                rng.random() < (0.09 if payment_method == "card" else 0.005)
            )
            currency = "USD" if (is_international and rng.random() < 0.45) else "INR"
            is_recurring = bool(rng.random() < (0.18 if payment_method == "card" else 0.08))

            if payment_method == "card":
                card_network = str(rng.choice(CARD_NETWORKS, p=[0.44, 0.34, 0.16, 0.04, 0.02]))
                card_type = str(rng.choice(CARD_TYPES, p=[0.45, 0.48, 0.07]))
            else:
                card_network = None
                card_type = None

            if rng.random() < 0.05:
                issuer_bank = None
            else:
                issuer_bank = str(
                    rng.choice(ISSUER_BANKS, p=[0.26, 0.21, 0.22, 0.13, 0.10, 0.08])
                )

            null_device_p = 0.10 if is_recurring else 0.02
            device_type = (
                None if rng.random() < null_device_p else str(rng.choice(DEVICE_TYPES, p=[0.66, 0.28, 0.06]))
            )

        # Flush only events with timestamp STRICTLY less than current ts_ns
        if ts_ns > last_ts_ns:
            _flush_pending(ts_ns)
            last_ts_ns = ts_ns

        ts_utc = pd.Timestamp(ts_ns, unit="ns", tz="UTC")
        ts_ist = ts_utc + IST_OFFSET

        order_hour = int(ts_ist.hour)
        order_day_of_week = int(ts_ist.day_of_week)
        is_weekend = bool(order_day_of_week >= 5)
        day_of_month = int(ts_ist.day)
        days_in_month = calendar.monthrange(int(ts_ist.year), int(ts_ist.month))[1]
        days_until_month_end = int(days_in_month - day_of_month)
        is_month_end = bool(day_of_month >= 25)
        customer_tenure_days = int(
            cust_signup_days_ago[cust_idx] + max(0, (ts_utc - sim_start_utc).days)
        )

        # Read strictly past rolling features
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
            if len(i_hist) >= 2:
                issuer_fail_rate_1h = round(
                    issuer_fail_sum.get(issuer_bank, 0) / len(i_hist), 4
                )

        in_outage = False
        if issuer_bank is not None:
            for w_s, w_e in outage_map.get((issuer_bank, payment_method), []):
                if w_s <= ts_ns <= w_e:
                    in_outage = True
                    break

        # Realistic causal failure log-odds (no deterministic rules, realistic overlap)
        log_odds = intercept + float(cust_risk_bias[cust_idx])
        log_odds += {"upi": 0.14, "card": 0.05, "netbanking": 0.52, "wallet": -0.22}[payment_method]
        if issuer_bank is not None:
            log_odds += {
                "HDFC": -0.20, "ICICI": -0.10, "KOTAK": 0.00,
                "AXIS": 0.18, "SBI": 0.35, "OTHER": 0.45,
            }[issuer_bank]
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

        if amount_inr > 15_000:
            log_odds += 0.85
        elif amount_inr > 6_000:
            log_odds += 0.45
        elif amount_inr > 2_500:
            log_odds += 0.18
        if payment_method == "upi" and amount_inr > 5_000:
            log_odds += 0.65
        if payment_method == "wallet" and amount_inr > 3_000:
            log_odds += 0.80

        if is_international:
            log_odds += 1.00
            if amount_inr > 5_000:
                log_odds += 0.50
        if is_recurring:
            log_odds += 0.42
            if is_month_end:
                log_odds += 0.60
        if customer_tenure_days < 30:
            log_odds += 0.35
            if amount_inr > 3_000:
                log_odds += 0.45
        elif customer_tenure_days > 365:
            log_odds -= 0.18
        if attempt_number >= 2:
            log_odds += 0.80 * (attempt_number - 1)
        if device_type == "mobile" and payment_method == "card":
            log_odds += 0.25
        elif device_type == "desktop" and payment_method == "card":
            log_odds -= 0.12
        if 19 <= order_hour <= 22:
            log_odds += 0.40 if payment_method in ("upi", "netbanking") else 0.18
        elif 1 <= order_hour <= 5:
            log_odds += 0.28
        if is_weekend and payment_method == "netbanking":
            log_odds += 0.28
        if is_month_end:
            log_odds += 0.28
        if in_outage:
            log_odds += 2.25
        if past_fail_rate_30d is not None and past_attempts_30d >= 2:
            log_odds += 1.30 * (past_fail_rate_30d - 0.12)
        if issuer_fail_rate_1h is not None and issuer_fail_rate_1h > 0.20:
            log_odds += 0.80
        if merchant_method_fail_rate_24h is not None and merchant_method_fail_rate_24h > 0.16:
            log_odds += 0.42

        fail_prob = float(np.clip(_sigmoid(log_odds), 0.01, 0.92))
        payment_failed = int(rng.random() < fail_prob)
        gateway_status = "failed" if payment_failed == 1 else "captured"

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
            error_code, error_source, error_step, error_reason, error_description = (
                _sample_error_metadata(rng, failure_category, payment_method)
            )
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
                rng, failure_category, amount_inr, ts_utc, is_recurring
            )

            # Schedule timestamped retries ONLY for retryable failures (never risk_or_fraud_block or invalid_instrument)
            if (
                attempt_number < 3
                and failure_category not in ("risk_or_fraud_block", "invalid_instrument")
                and rng.random() < 0.30
            ):
                delay_s = _retry_delay_seconds(rng, failure_category)
                retry_ts_ns = ts_ns + delay_s * 1_000_000_000
                if retry_ts_ns < sim_end_ns:
                    retry_seq += 1
                    heapq.heappush(
                        retry_heap,
                        (
                            retry_ts_ns,
                            retry_seq,
                            (
                                cust_idx, order_num, payment_method, attempt_number + 1,
                                amount_inr, currency, card_network, card_type,
                                issuer_bank, is_international, is_recurring, device_type,
                            ),
                        ),
                    )
        else:
            failure_category = None
            error_code = None
            error_source = None
            error_step = None
            error_reason = None
            error_description = None
            gateway_latency_ms = None if rng.random() < 0.01 else int(rng.integers(250, 2_200))
            recovery_strategy = None
            action_taken_at = pd.NaT
            action_cost_inr = None
            recovered = None
            recovered_amount_inr = None
            time_to_recovery_sec = None

        # Record row only if inside observation window (warm-up rows only feed history!)
        if ts_ns >= obs_start_ns:
            obs_rows.append(
                {
                    "payment_id": f"pay_{obs_payment_num:06d}",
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
                    "day_of_month": day_of_month,
                    "is_month_end": is_month_end,
                    "days_until_month_end": days_until_month_end,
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
            obs_payment_num += 1

        # Buffer current event so same-second events NEVER see each other
        pending_history.append((ts_ns, cust_idx, payment_method, issuer_bank, payment_failed))

    df = pd.DataFrame(obs_rows, columns=COLUMNS_V04)
    return _apply_dtypes_v04(df)


def _apply_dtypes_v04(df: pd.DataFrame) -> pd.DataFrame:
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
    df["day_of_month"] = df["day_of_month"].astype("int8")
    df["is_month_end"] = df["is_month_end"].astype("bool")
    df["days_until_month_end"] = df["days_until_month_end"].astype("int8")
    df["device_type"] = df["device_type"].astype("category")
    df["customer_tenure_days"] = df["customer_tenure_days"].astype("int32")
    df["customer_past_attempts_30d"] = df["customer_past_attempts_30d"].astype("int32")
    df["customer_past_fail_rate_30d"] = df["customer_past_fail_rate_30d"].astype("float32")
    df["merchant_method_fail_rate_24h"] = df["merchant_method_fail_rate_24h"].astype("float32")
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


def chronological_calendar_split_v04(
    df: pd.DataFrame,
    train_days: int = 90,
    val_days: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """90d / 30d / 30d order-grouped chronological split (full month-end in every split!)."""
    start = df["attempted_at"].min().normalize()
    val_cutoff = start + pd.Timedelta(days=train_days)
    test_cutoff = start + pd.Timedelta(days=train_days + val_days)

    order_first_ts = df.groupby("order_id", observed=True)["attempted_at"].min()
    train_orders = set(order_first_ts[order_first_ts < val_cutoff].index)
    val_orders = set(order_first_ts[(order_first_ts >= val_cutoff) & (order_first_ts < test_cutoff)].index)
    test_orders = set(order_first_ts[order_first_ts >= test_cutoff].index)

    train_df = df[df["order_id"].isin(train_orders)].sort_values("attempted_at").reset_index(drop=True)
    val_df = df[df["order_id"].isin(val_orders)].sort_values("attempted_at").reset_index(drop=True)
    test_df = df[df["order_id"].isin(test_orders)].sort_values("attempted_at").reset_index(drop=True)
    return train_df, val_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PayRevive v0.4 synthetic dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("ml/data/v04"))
    args = parser.parse_args()

    cfg = GeneratorConfigV04(seed=args.seed, output_dir=args.output_dir)
    print(f"Generating v0.4 dataset (burn-in={cfg.warmup_days}d, obs={cfg.obs_days}d, seed={cfg.seed})...")
    df = generate_dataset_v04(cfg)
    train_df, val_df, test_df = chronological_calendar_split_v04(df)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cfg.output_dir / "payments_full.parquet", index=False)
    train_df.to_parquet(cfg.output_dir / "train.parquet", index=False)
    val_df.to_parquet(cfg.output_dir / "val.parquet", index=False)
    test_df.to_parquet(cfg.output_dir / "test.parquet", index=False)
    df.head(100).to_csv(cfg.output_dir / "sample_payments_100.csv", index=False)

    print(f"Saved v0.4 dataset to {cfg.output_dir}")
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]} | Fail rate: {df['payment_failed'].mean()*100:.2f}%")
    print(
        f"Splits (90d/30d/30d): "
        f"train={len(train_df):,} ({train_df['payment_failed'].mean()*100:.2f}%), "
        f"val={len(val_df):,} ({val_df['payment_failed'].mean()*100:.2f}%), "
        f"test={len(test_df):,} ({test_df['payment_failed'].mean()*100:.2f}%)"
    )


if __name__ == "__main__":
    main()
