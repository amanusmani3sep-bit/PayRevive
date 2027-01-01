"""Canonical v0.4 schema aligned with PayRevive audit improvements.

Changes from v0.3 (37 cols -> 40 cols):
- Added 3 valid pre-payment T0 calendar features:
  day_of_month, is_month_end, days_until_month_end
- Rail-compatible T1 ERROR_METADATA_BY_METHOD (0 impossible cross-method combos)
- Overlapping/ambiguous error_reason values so T1 diagnosis is NOT a 1-to-1 lookup
"""

from __future__ import annotations

from .schema import (
    ACTION_COSTS_INR,
    CARD_NETWORKS,
    CARD_TYPES,
    CURRENCIES,
    DEVICE_TYPES,
    ERROR_SOURCES,
    ERROR_STEPS,
    FAILURE_CATEGORIES,
    GATEWAY_STATUSES,
    GUARDRAIL_ALLOWED_ACTIONS,
    ID_COLUMNS,
    ISSUER_BANKS,
    PAYMENT_METHODS,
    RECOVERY_PROB_MATRIX,
    RECOVERY_STRATEGIES,
    RECOVERY_WINDOW_HOURS,
    T1_COLUMNS,
    T2_COLUMNS,
    TIMESTAMP_COLUMNS,
)

NEW_CALENDAR_FEATURES: list[str] = [
    "day_of_month",
    "is_month_end",
    "days_until_month_end",
]

COLUMNS_V04: list[str] = [
    # T0: Identifiers & Timestamp (4)
    "payment_id",
    "order_id",
    "customer_id",
    "attempted_at",
    # T0: Pre-payment & derived features (21)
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
    "day_of_month",
    "is_month_end",
    "days_until_month_end",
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

assert len(COLUMNS_V04) == 40, f"Expected 40 columns, got {len(COLUMNS_V04)}"

T0_FEATURES_V04: list[str] = [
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
    "day_of_month",
    "is_month_end",
    "days_until_month_end",
    "device_type",
    "customer_tenure_days",
    "customer_past_attempts_30d",
    "customer_past_fail_rate_30d",
    "merchant_method_fail_rate_24h",
    "issuer_fail_rate_1h",
]

# Explicit forbidden error_reason sets per payment_method (for validation)
DISALLOWED_ERROR_REASONS_BY_METHOD: dict[str, set[str]] = {
    "upi": {"expired_card", "invalid_cvv", "credit_limit_exceeded", "three_ds_failed"},
    "card": {"invalid_vpa", "upi_pin_failed", "psp_unavailable"},
    "netbanking": {
        "invalid_vpa",
        "upi_pin_failed",
        "psp_unavailable",
        "expired_card",
        "invalid_cvv",
        "credit_limit_exceeded",
        "three_ds_failed",
    },
    "wallet": {
        "invalid_vpa",
        "upi_pin_failed",
        "psp_unavailable",
        "expired_card",
        "invalid_cvv",
        "credit_limit_exceeded",
        "three_ds_failed",
    },
}

# Tuple format: (error_code, error_source, error_step, error_reason, error_description)
# Notice several shared/ambiguous error_reason values (e.g., bank_declined,
# payment_processing_failed, gateway_error, transaction_declined) intentionally appear
# across multiple failure categories so T1 diagnosis cannot rely on a 1-to-1 lookup.
_SHARED_DECLINE = (
    "BAD_REQUEST_ERROR",
    "bank",
    "payment_authorization",
    "bank_declined",
    "Payment was declined by the issuing bank.",
)
_SHARED_PROC_FAILED = (
    "GATEWAY_ERROR",
    "gateway",
    "payment_authorization",
    "payment_processing_failed",
    "Payment could not be processed due to an upstream error.",
)
_SHARED_TXN_DECLINED = (
    "BAD_REQUEST_ERROR",
    "bank",
    "payment_authorization",
    "transaction_declined",
    "Transaction declined during authorization.",
)
_SHARED_TIMED_OUT = (
    "GATEWAY_ERROR",
    "gateway",
    "payment_authorization",
    "payment_timed_out",
    "Payment request timed out while waiting for response.",
)
_SHARED_AUTH_GENERIC = (
    "BAD_REQUEST_ERROR",
    "customer",
    "payment_authentication",
    "authentication_failed",
    "Customer authentication could not be completed.",
)

def _entries_for_category(category: str, method: str) -> list[tuple[str, str, str, str, str]]:
    if category == "insufficient_funds":
        items = [
            (
                "BAD_REQUEST_ERROR",
                "bank",
                "payment_authorization",
                "insufficient_funds",
                "Insufficient balance in the customer account.",
            ),
            _SHARED_DECLINE,
            _SHARED_TXN_DECLINED,
        ]
        if method == "card":
            items.append(
                (
                    "BAD_REQUEST_ERROR",
                    "bank",
                    "payment_authorization",
                    "credit_limit_exceeded",
                    "Card credit limit exceeded for this purchase.",
                )
            )
        return items

    if category == "issuer_downtime":
        items = [
            (
                "SERVER_ERROR",
                "bank",
                "payment_authorization",
                "bank_server_unavailable",
                "Issuing bank server is temporarily unavailable.",
            ),
            _SHARED_PROC_FAILED,
            _SHARED_TIMED_OUT,
        ]
        if method == "upi":
            items.append(
                (
                    "GATEWAY_ERROR",
                    "bank",
                    "payment_initiation",
                    "psp_unavailable",
                    "UPI PSP handle bank is temporarily unavailable.",
                )
            )
        return items

    if category == "network_timeout":
        return [
            _SHARED_TIMED_OUT,
            (
                "GATEWAY_ERROR",
                "customer",
                "payment_authentication",
                "network_disconnected",
                "Connection dropped before payment completed.",
            ),
            _SHARED_PROC_FAILED,
        ]

    if category == "authentication_failed":
        items = [_SHARED_AUTH_GENERIC]
        if method == "card":
            items.append(
                (
                    "BAD_REQUEST_ERROR",
                    "customer",
                    "payment_authentication",
                    "three_ds_failed",
                    "3DS OTP verification failed or was cancelled.",
                )
            )
        elif method == "upi":
            items.append(
                (
                    "BAD_REQUEST_ERROR",
                    "customer",
                    "payment_authentication",
                    "upi_pin_failed",
                    "Incorrect UPI PIN entered or collect request expired.",
                )
            )
        else:
            items.append(_SHARED_TXN_DECLINED)
        return items

    if category == "risk_or_fraud_block":
        return [
            (
                "BAD_REQUEST_ERROR",
                "bank",
                "payment_authorization",
                "risk_check_failed",
                "Payment blocked by issuer risk and fraud controls.",
            ),
            (
                "BAD_REQUEST_ERROR",
                "business",
                "payment_initiation",
                "velocity_limit_hit",
                "Transaction blocked due to velocity threshold.",
            ),
            _SHARED_DECLINE,
        ]

    if category == "invalid_instrument":
        if method == "upi":
            return [
                (
                    "BAD_REQUEST_ERROR",
                    "customer",
                    "payment_initiation",
                    "invalid_vpa",
                    "Entered UPI VPA is invalid or inactive.",
                ),
                _SHARED_TXN_DECLINED,
            ]
        if method == "card":
            return [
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
                    "Card CVV verification failed.",
                ),
                _SHARED_DECLINE,
            ]
        return [
            (
                "BAD_REQUEST_ERROR",
                "customer",
                "payment_initiation",
                "instrument_inactive",
                "Selected payment account or wallet is inactive.",
            ),
            _SHARED_TXN_DECLINED,
        ]

    if category == "limit_exceeded":
        return [
            (
                "BAD_REQUEST_ERROR",
                "bank",
                "payment_authorization",
                "daily_limit_exceeded",
                "Transaction exceeded the daily limit set by the bank.",
            ),
            (
                "BAD_REQUEST_ERROR",
                "bank",
                "payment_initiation",
                "per_txn_limit_exceeded",
                "Amount exceeds per-transaction limit for this method.",
            ),
            _SHARED_DECLINE,
        ]

    # other_unknown
    return [
        (
            "GATEWAY_ERROR",
            "internal",
            "payment_capture",
            "unmapped_gateway_error",
            "Payment failed due to an unspecified error.",
        ),
        _SHARED_PROC_FAILED,
        _SHARED_AUTH_GENERIC,
    ]


ERROR_METADATA_BY_METHOD: dict[tuple[str, str], list[tuple[str, str, str, str, str]]] = {
    (cat, method): _entries_for_category(cat, method)
    for cat in FAILURE_CATEGORIES
    for method in PAYMENT_METHODS
}

__all__ = [
    "ACTION_COSTS_INR",
    "CARD_NETWORKS",
    "CARD_TYPES",
    "COLUMNS_V04",
    "CURRENCIES",
    "DEVICE_TYPES",
    "DISALLOWED_ERROR_REASONS_BY_METHOD",
    "ERROR_METADATA_BY_METHOD",
    "ERROR_SOURCES",
    "ERROR_STEPS",
    "FAILURE_CATEGORIES",
    "GATEWAY_STATUSES",
    "GUARDRAIL_ALLOWED_ACTIONS",
    "ID_COLUMNS",
    "ISSUER_BANKS",
    "NEW_CALENDAR_FEATURES",
    "PAYMENT_METHODS",
    "RECOVERY_PROB_MATRIX",
    "RECOVERY_STRATEGIES",
    "RECOVERY_WINDOW_HOURS",
    "T0_FEATURES_V04",
    "T1_COLUMNS",
    "T2_COLUMNS",
    "TIMESTAMP_COLUMNS",
]
