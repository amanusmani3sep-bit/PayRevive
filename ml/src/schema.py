"""Canonical schema constants aligned with docs/ml_schema.md and docs/ml_dataset_design.md."""

from __future__ import annotations

# Exact 37-column ordering from docs/ml_dataset_design.md
COLUMNS: list[str] = [
    # T0: Identifiers & Timestamp (4)
    "payment_id",
    "order_id",
    "customer_id",
    "attempted_at",
    # T0: Pre-payment & derived features (18)
    "amount_inr",
    "currency",
    "payment_method",
    "card_network",
    "card_type",
    "issuer_bank",
    "is_international",
    "is_recurring",
    "attempt_number",
    "order_hour",
    "order_day_of_week",
    "is_weekend",
    "device_type",
    "customer_tenure_days",
    "customer_past_attempts_30d",
    "customer_past_fail_rate_30d",
    "merchant_method_fail_rate_24h",
    "issuer_fail_rate_1h",
    # T1: Post-payment outcome & diagnosis (9)
    "gateway_status",
    "payment_failed",
    "error_code",
    "error_source",
    "error_step",
    "error_reason",
    "error_description",
    "gateway_latency_ms",
    "failure_category",
    # T2: Recovery decision & outcome (6)
    "recovery_strategy",
    "action_taken_at",
    "action_cost_inr",
    "recovered",
    "recovered_amount_inr",
    "time_to_recovery_sec",
]

assert len(COLUMNS) == 37, f"Expected 37 columns, got {len(COLUMNS)}"

ID_COLUMNS: list[str] = ["payment_id", "order_id", "customer_id"]
TIMESTAMP_COLUMNS: list[str] = ["attempted_at", "action_taken_at"]

T0_FEATURES: list[str] = [
    "amount_inr",
    "currency",
    "payment_method",
    "card_network",
    "card_type",
    "issuer_bank",
    "is_international",
    "is_recurring",
    "attempt_number",
    "order_hour",
    "order_day_of_week",
    "is_weekend",
    "device_type",
    "customer_tenure_days",
    "customer_past_attempts_30d",
    "customer_past_fail_rate_30d",
    "merchant_method_fail_rate_24h",
    "issuer_fail_rate_1h",
]

T1_COLUMNS: list[str] = [
    "gateway_status",
    "payment_failed",
    "error_code",
    "error_source",
    "error_step",
    "error_reason",
    "error_description",
    "gateway_latency_ms",
    "failure_category",
]

T2_COLUMNS: list[str] = [
    "recovery_strategy",
    "action_taken_at",
    "action_cost_inr",
    "recovered",
    "recovered_amount_inr",
    "time_to_recovery_sec",
]

# Allowed enum values
CURRENCIES = ["INR", "USD"]
PAYMENT_METHODS = ["card", "upi", "netbanking", "wallet"]
CARD_NETWORKS = ["visa", "mastercard", "rupay", "amex", "other"]
CARD_TYPES = ["credit", "debit", "prepaid"]
ISSUER_BANKS = ["HDFC", "ICICI", "SBI", "AXIS", "KOTAK", "OTHER"]
DEVICE_TYPES = ["mobile", "desktop", "tablet"]
GATEWAY_STATUSES = ["captured", "failed"]

FAILURE_CATEGORIES = [
    "insufficient_funds",
    "issuer_downtime",
    "network_timeout",
    "authentication_failed",
    "risk_or_fraud_block",
    "invalid_instrument",
    "limit_exceeded",
    "other_unknown",
]

ERROR_SOURCES = ["bank", "gateway", "customer", "business", "internal"]
ERROR_STEPS = [
    "payment_initiation",
    "payment_authentication",
    "payment_authorization",
    "payment_capture",
]

RECOVERY_STRATEGIES = [
    "immediate_retry",
    "delayed_retry_30m",
    "delayed_retry_24h",
    "payment_link_whatsapp",
    "email_reminder_link",
    "suggest_alternate_method",
    "no_action_manual_review",
]

# Guardrails matching docs/ml_schema.md Section 5.1
GUARDRAIL_ALLOWED_ACTIONS: dict[str, list[str]] = {
    "risk_or_fraud_block": ["no_action_manual_review"],
    "invalid_instrument": [
        "payment_link_whatsapp",
        "email_reminder_link",
        "suggest_alternate_method",
    ],
}

ACTION_COSTS_INR: dict[str, float] = {
    "immediate_retry": 0.25,
    "delayed_retry_30m": 0.25,
    "delayed_retry_24h": 0.50,
    "payment_link_whatsapp": 1.80,
    "email_reminder_link": 0.30,
    "suggest_alternate_method": 0.40,
    "no_action_manual_review": 0.00,
}

# Realistic Razorpay-style error metadata per failure_category
ERROR_METADATA: dict[str, list[tuple[str, str, str, str, str]]] = {
    "insufficient_funds": [
        (
            "BAD_REQUEST_ERROR",
            "bank",
            "payment_authorization",
            "insufficient_funds",
            "Payment failed due to insufficient funds in the account.",
        ),
        (
            "BAD_REQUEST_ERROR",
            "bank",
            "payment_authorization",
            "credit_limit_exceeded",
            "Payment declined as the card credit limit was exceeded.",
        ),
    ],
    "issuer_downtime": [
        (
            "SERVER_ERROR",
            "bank",
            "payment_authorization",
            "bank_server_unavailable",
            "Issuing bank server is temporarily unavailable.",
        ),
        (
            "GATEWAY_ERROR",
            "bank",
            "payment_initiation",
            "psp_unavailable",
            "UPI PSP handle bank is experiencing downtime.",
        ),
    ],
    "network_timeout": [
        (
            "GATEWAY_ERROR",
            "gateway",
            "payment_authorization",
            "payment_timed_out",
            "Payment request timed out while waiting for gateway response.",
        ),
        (
            "GATEWAY_ERROR",
            "customer",
            "payment_authentication",
            "network_disconnected",
            "Connection dropped before authentication completed.",
        ),
    ],
    "authentication_failed": [
        (
            "BAD_REQUEST_ERROR",
            "customer",
            "payment_authentication",
            "authentication_failed",
            "3DS OTP verification failed or was cancelled by the customer.",
        ),
        (
            "BAD_REQUEST_ERROR",
            "customer",
            "payment_authentication",
            "upi_pin_failed",
            "Customer entered an incorrect UPI PIN or timed out.",
        ),
    ],
    "risk_or_fraud_block": [
        (
            "BAD_REQUEST_ERROR",
            "bank",
            "payment_authorization",
            "risk_check_failed",
            "Payment blocked by issuer risk and fraud rules.",
        ),
        (
            "BAD_REQUEST_ERROR",
            "business",
            "payment_initiation",
            "velocity_limit_hit",
            "Transaction blocked due to suspicious velocity pattern.",
        ),
    ],
    "invalid_instrument": [
        (
            "BAD_REQUEST_ERROR",
            "customer",
            "payment_initiation",
            "invalid_vpa",
            "The entered UPI VPA is invalid or inactive.",
        ),
        (
            "BAD_REQUEST_ERROR",
            "bank",
            "payment_authorization",
            "expired_card",
            "The card used for payment has expired.",
        ),
        (
            "BAD_REQUEST_ERROR",
            "customer",
            "payment_authorization",
            "invalid_cvv",
            "Card security code verification failed.",
        ),
    ],
    "limit_exceeded": [
        (
            "BAD_REQUEST_ERROR",
            "bank",
            "payment_authorization",
            "daily_limit_exceeded",
            "Transaction exceeded the daily payment limit set by the bank.",
        ),
        (
            "BAD_REQUEST_ERROR",
            "bank",
            "payment_initiation",
            "per_txn_limit_exceeded",
            "Transaction amount exceeds per-transaction limit for this method.",
        ),
    ],
    "other_unknown": [
        (
            "GATEWAY_ERROR",
            "internal",
            "payment_capture",
            "unmapped_gateway_error",
            "Payment failed due to an unspecified error.",
        ),
    ],
}

# Recovery success probabilities conditioned on (failure_category, recovery_strategy)
# Strong, realistic uplift differences so Thompson Sampling can learn meaningful policies.
RECOVERY_PROB_MATRIX: dict[str, dict[str, float]] = {
    "insufficient_funds": {
        "immediate_retry": 0.06,
        "delayed_retry_30m": 0.14,
        "delayed_retry_24h": 0.46,
        "payment_link_whatsapp": 0.34,
        "email_reminder_link": 0.38,
        "suggest_alternate_method": 0.28,
        "no_action_manual_review": 0.00,
    },
    "issuer_downtime": {
        "immediate_retry": 0.15,
        "delayed_retry_30m": 0.62,
        "delayed_retry_24h": 0.48,
        "payment_link_whatsapp": 0.30,
        "email_reminder_link": 0.22,
        "suggest_alternate_method": 0.56,
        "no_action_manual_review": 0.00,
    },
    "network_timeout": {
        "immediate_retry": 0.66,
        "delayed_retry_30m": 0.50,
        "delayed_retry_24h": 0.28,
        "payment_link_whatsapp": 0.32,
        "email_reminder_link": 0.20,
        "suggest_alternate_method": 0.35,
        "no_action_manual_review": 0.00,
    },
    "authentication_failed": {
        "immediate_retry": 0.18,
        "delayed_retry_30m": 0.22,
        "delayed_retry_24h": 0.20,
        "payment_link_whatsapp": 0.54,
        "email_reminder_link": 0.36,
        "suggest_alternate_method": 0.40,
        "no_action_manual_review": 0.00,
    },
    "risk_or_fraud_block": {
        "no_action_manual_review": 0.00,
    },
    "invalid_instrument": {
        "payment_link_whatsapp": 0.44,
        "email_reminder_link": 0.34,
        "suggest_alternate_method": 0.48,
    },
    "limit_exceeded": {
        "immediate_retry": 0.04,
        "delayed_retry_30m": 0.08,
        "delayed_retry_24h": 0.50,
        "payment_link_whatsapp": 0.30,
        "email_reminder_link": 0.26,
        "suggest_alternate_method": 0.58,
        "no_action_manual_review": 0.00,
    },
    "other_unknown": {
        "immediate_retry": 0.18,
        "delayed_retry_30m": 0.26,
        "delayed_retry_24h": 0.24,
        "payment_link_whatsapp": 0.28,
        "email_reminder_link": 0.20,
        "suggest_alternate_method": 0.25,
        "no_action_manual_review": 0.00,
    },
}

RECOVERY_WINDOW_HOURS = 48
