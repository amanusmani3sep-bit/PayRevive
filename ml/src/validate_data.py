"""Validation checks for PayRevive synthetic payment dataset and splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .schema import (
    CARD_NETWORKS,
    CARD_TYPES,
    COLUMNS,
    CURRENCIES,
    DEVICE_TYPES,
    ERROR_SOURCES,
    ERROR_STEPS,
    FAILURE_CATEGORIES,
    GATEWAY_STATUSES,
    GUARDRAIL_ALLOWED_ACTIONS,
    ISSUER_BANKS,
    PAYMENT_METHODS,
    RECOVERY_STRATEGIES,
)


def _check_enum(series: pd.Series, allowed: list[str], name: str, errors: list[str]) -> None:
    vals = set(series.dropna().astype(str).unique())
    invalid = vals - set(allowed)
    if invalid:
        errors.append(f"Invalid enum values in '{name}': {sorted(invalid)}")


def validate_dataset(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> list[str]:
    errors: list[str] = []

    # 1. Exact column schema and order
    if list(df.columns) != COLUMNS:
        errors.append(
            f"Column mismatch: expected {len(COLUMNS)} canonical columns, got {len(df.columns)}"
        )
        return errors

    # 2. Uniqueness & basic value constraints
    if df["payment_id"].isna().any() or not df["payment_id"].is_unique:
        errors.append("payment_id must be non-null and unique")
    if (df["amount_inr"] <= 0).any():
        errors.append("amount_inr must be strictly positive")
    if (df["attempt_number"] < 1).any():
        errors.append("attempt_number must be >= 1")
    if not df["order_hour"].between(0, 23).all():
        errors.append("order_hour out of range [0, 23]")
    if not df["order_day_of_week"].between(0, 6).all():
        errors.append("order_day_of_week out of range [0, 6]")

    # 3. Enum checks
    _check_enum(df["currency"], CURRENCIES, "currency", errors)
    _check_enum(df["payment_method"], PAYMENT_METHODS, "payment_method", errors)
    _check_enum(df["card_network"], CARD_NETWORKS, "card_network", errors)
    _check_enum(df["card_type"], CARD_TYPES, "card_type", errors)
    _check_enum(df["issuer_bank"], ISSUER_BANKS, "issuer_bank", errors)
    _check_enum(df["device_type"], DEVICE_TYPES, "device_type", errors)
    _check_enum(df["gateway_status"], GATEWAY_STATUSES, "gateway_status", errors)
    _check_enum(df["error_source"], ERROR_SOURCES, "error_source", errors)
    _check_enum(df["error_step"], ERROR_STEPS, "error_step", errors)
    _check_enum(df["failure_category"], FAILURE_CATEGORIES, "failure_category", errors)
    _check_enum(df["recovery_strategy"], RECOVERY_STRATEGIES, "recovery_strategy", errors)

    # 4. Structural null / T0-T1-T2 lifecycle checks
    non_card = df["payment_method"] != "card"
    if df.loc[non_card, "card_network"].notna().any():
        errors.append("Non-card payments must have null card_network")
    if df.loc[non_card, "card_type"].notna().any():
        errors.append("Non-card payments must have null card_type")

    succeeded = df["payment_failed"] == 0
    failed = df["payment_failed"] == 1

    if not (df.loc[succeeded, "gateway_status"] == "captured").all():
        errors.append("payment_failed == 0 must have gateway_status == 'captured'")
    if not (df.loc[failed, "gateway_status"] == "failed").all():
        errors.append("payment_failed == 1 must have gateway_status == 'failed'")

    t1_null_on_success = [
        "error_code",
        "error_source",
        "error_step",
        "error_reason",
        "error_description",
        "failure_category",
    ]
    for col in t1_null_on_success:
        if df.loc[succeeded, col].notna().any():
            errors.append(f"T1 column '{col}' must be null when payment_failed == 0")
        if df.loc[failed, col].isna().any():
            errors.append(f"T1 column '{col}' must be non-null when payment_failed == 1")

    t2_null_on_success = [
        "recovery_strategy",
        "action_taken_at",
        "action_cost_inr",
        "recovered",
        "recovered_amount_inr",
        "time_to_recovery_sec",
    ]
    for col in t2_null_on_success:
        if df.loc[succeeded, col].notna().any():
            errors.append(f"T2 column '{col}' must be null when payment_failed == 0")

    unrecovered = failed & (df["recovered"] == 0)
    recovered = failed & (df["recovered"] == 1)
    if df.loc[unrecovered, "time_to_recovery_sec"].notna().any():
        errors.append("time_to_recovery_sec must be null when recovered == 0")
    if df.loc[recovered, "time_to_recovery_sec"].isna().any():
        errors.append("time_to_recovery_sec must be non-null when recovered == 1")
    if (df.loc[unrecovered, "recovered_amount_inr"] != 0).any():
        errors.append("recovered_amount_inr must be 0 when recovered == 0")
    if (df.loc[recovered, "recovered_amount_inr"] != df.loc[recovered, "amount_inr"]).any():
        errors.append("recovered_amount_inr must equal amount_inr when recovered == 1")

    # Recovery timestamp must be strictly after attempted_at
    if (df.loc[failed, "action_taken_at"] <= df.loc[failed, "attempted_at"]).any():
        errors.append("T2 action_taken_at must be strictly after T0 attempted_at")

    # Guardrail compliance
    for cat, allowed_actions in GUARDRAIL_ALLOWED_ACTIONS.items():
        subset = df[df["failure_category"] == cat]
        bad = set(subset["recovery_strategy"].dropna().astype(str)) - set(allowed_actions)
        if bad:
            errors.append(f"Guardrail violated for {cat}: disallowed actions {sorted(bad)}")

    # 5. Rolling feature & leakage checks
    no_prior = df["customer_past_attempts_30d"] == 0
    if df.loc[no_prior, "customer_past_fail_rate_30d"].notna().any():
        errors.append("customer_past_fail_rate_30d must be null when past attempts == 0")
    has_prior = df["customer_past_attempts_30d"] > 0
    if not df.loc[has_prior, "customer_past_fail_rate_30d"].between(0.0, 1.0).all():
        errors.append("customer_past_fail_rate_30d must be in [0.0, 1.0]")

    if not df["attempted_at"].is_monotonic_increasing:
        errors.append("Full dataset attempted_at must be sorted chronologically")

    # Spot-check strictly-past rolling count on first 200 rows
    sample_custs = df["customer_id"].head(200).unique()[:25]
    ns_30d = pd.Timedelta(days=30)
    for cid in sample_custs:
        sub = df[df["customer_id"] == cid].reset_index(drop=True)
        for i, row in sub.iterrows():
            past = sub.loc[: i - 1] if i > 0 else sub.iloc[0:0]
            past_30d = past[(row["attempted_at"] - past["attempted_at"]) <= ns_30d]
            if len(past_30d) != row["customer_past_attempts_30d"]:
                errors.append(f"Rolling count mismatch (possible leakage) for {row['payment_id']}")
                break

    # 6. Split integrity checks
    if len(train_df) + len(val_df) + len(test_df) != len(df):
        errors.append("Split sizes do not sum to full dataset size")

    tr_ord = set(train_df["order_id"])
    va_ord = set(val_df["order_id"])
    te_ord = set(test_df["order_id"])
    if (tr_ord & va_ord) or (tr_ord & te_ord) or (va_ord & te_ord):
        errors.append("order_id leakage detected across train/val/test splits")

    tr_first_max = train_df.groupby("order_id", observed=True)["attempted_at"].min().max()
    va_first_min = val_df.groupby("order_id", observed=True)["attempted_at"].min().min()
    va_first_max = val_df.groupby("order_id", observed=True)["attempted_at"].min().max()
    te_first_min = test_df.groupby("order_id", observed=True)["attempted_at"].min().min()
    if tr_first_max > va_first_min or va_first_max > te_first_min:
        errors.append("Chronological ordering violated across order cohorts in splits")

    return errors


def print_summary(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    errors: list[str],
) -> None:
    print("=== PayRevive Dataset Validation Report ===")
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
    print(f"Date range: {df['attempted_at'].min()} -> {df['attempted_at'].max()}")
    print(
        f"Overall failure rate: {df['payment_failed'].mean() * 100:.2f}% "
        f"({int(df['payment_failed'].sum()):,} / {len(df):,})"
    )
    print(
        f"Splits -> train: {len(train_df):,} ({train_df['payment_failed'].mean()*100:.2f}% fail), "
        f"val: {len(val_df):,} ({val_df['payment_failed'].mean()*100:.2f}% fail), "
        f"test: {len(test_df):,} ({test_df['payment_failed'].mean()*100:.2f}% fail)"
    )

    print("\nMissing value counts (non-zero only):")
    nulls = df.isna().sum()
    for col, cnt in nulls[nulls > 0].items():
        print(f"  {col}: {cnt:,} ({cnt / len(df) * 100:.1f}%)")

    failed_df = df[df["payment_failed"] == 1]
    print("\nFailure category distribution (failed rows):")
    for cat, cnt in failed_df["failure_category"].value_counts().items():
        print(f"  {cat}: {cnt:,} ({cnt / len(failed_df) * 100:.1f}%)")

    print("\nRecovery rate (failed rows):", f"{failed_df['recovered'].mean() * 100:.2f}%")
    if errors:
        print(f"\nVALIDATION FAILED ({len(errors)} error(s)):")
        for err in errors:
            print(f"  - {err}")
    else:
        print("\nVALIDATION PASSED: 0 errors found.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate PayRevive synthetic datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path("ml/data"))
    args = parser.parse_args()

    df = pd.read_parquet(args.data_dir / "payments_full.parquet")
    train_df = pd.read_parquet(args.data_dir / "train.parquet")
    val_df = pd.read_parquet(args.data_dir / "val.parquet")
    test_df = pd.read_parquet(args.data_dir / "test.parquet")

    errors = validate_dataset(df, train_df, val_df, test_df)
    print_summary(df, train_df, val_df, test_df, errors)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
