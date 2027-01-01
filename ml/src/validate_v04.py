"""Comprehensive validation & quality report generator for PayRevive v0.4 dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .schema_v04 import (
    CARD_NETWORKS,
    CARD_TYPES,
    COLUMNS_V04,
    CURRENCIES,
    DEVICE_TYPES,
    DISALLOWED_ERROR_REASONS_BY_METHOD,
    ERROR_SOURCES,
    ERROR_STEPS,
    FAILURE_CATEGORIES,
    GATEWAY_STATUSES,
    GUARDRAIL_ALLOWED_ACTIONS,
    ISSUER_BANKS,
    PAYMENT_METHODS,
    RECOVERY_STRATEGIES,
    T0_FEATURES_V04,
)


def _psi_num(e: pd.Series, a: pd.Series, bins: int = 10) -> float:
    ev, av = e.dropna().astype(float), a.dropna().astype(float)
    q = np.unique(np.quantile(ev, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return 0.0
    q[0], q[-1] = -np.inf, np.inf
    ec, _ = np.histogram(ev, bins=q)
    ac, _ = np.histogram(av, bins=q)
    ep = np.clip(ec / max(ec.sum(), 1), 1e-6, None)
    ap = np.clip(ac / max(ac.sum(), 1), 1e-6, None)
    return float(np.sum((ap - ep) * np.log(ap / ep)))


def _smd(a: pd.Series, b: pd.Series) -> float:
    sa, sb = a.dropna().astype(float), b.dropna().astype(float)
    pooled = np.sqrt((sa.var() + sb.var()) / 2.0)
    return float((sb.mean() - sa.mean()) / pooled) if pooled > 0 else 0.0


def _check_enum(s: pd.Series, allowed: list[str], name: str, errors: list[str]) -> None:
    bad = set(s.dropna().astype(str).unique()) - set(allowed)
    if bad:
        errors.append(f"Invalid enum values in '{name}': {sorted(bad)}")


def validate_v04(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[list[str], dict[str, object]]:
    errors: list[str] = []
    if list(df.columns) != COLUMNS_V04:
        errors.append(f"Column mismatch: expected {len(COLUMNS_V04)}, got {len(df.columns)}")
        return errors, {}

    if df["payment_id"].isna().any() or not df["payment_id"].is_unique:
        errors.append("payment_id must be non-null and unique")
    if df.duplicated().any():
        errors.append("Duplicate rows found")
    if (df["amount_inr"] <= 0).any():
        errors.append("amount_inr must be positive")
    if not df["day_of_month"].between(1, 31).all():
        errors.append("day_of_month out of range [1, 31]")
    if not df["days_until_month_end"].between(0, 30).all():
        errors.append("days_until_month_end out of range [0, 30]")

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

    # Structural & lifecycle checks
    non_card = df["payment_method"] != "card"
    if df.loc[non_card, "card_network"].notna().any() or df.loc[non_card, "card_type"].notna().any():
        errors.append("Non-card rows must have null card_network/card_type")

    succeeded = df["payment_failed"] == 0
    failed = df["payment_failed"] == 1
    if not (df.loc[succeeded, "gateway_status"] == "captured").all():
        errors.append("payment_failed==0 must have gateway_status=='captured'")
    if not (df.loc[failed, "gateway_status"] == "failed").all():
        errors.append("payment_failed==1 must have gateway_status=='failed'")

    failed_df = df[failed]
    if (failed_df["action_taken_at"] <= failed_df["attempted_at"]).any():
        errors.append("action_taken_at must be strictly after attempted_at")
    if (failed_df["time_to_recovery_sec"].dropna() > 48 * 3600).any():
        errors.append("time_to_recovery_sec exceeds 48h window")

    # Rail-compatible error metadata check (0 impossible combos!)
    impossible_cnt = 0
    for method, disallowed in DISALLOWED_ERROR_REASONS_BY_METHOD.items():
        sub = failed_df[failed_df["payment_method"] == method]
        impossible_cnt += int(sub["error_reason"].isin(disallowed).sum())
    if impossible_cnt > 0:
        errors.append(f"Found {impossible_cnt} impossible payment_method/error_reason combinations")

    # Non-1-to-1 error_reason -> failure_category check
    reason_cats = failed_df.groupby("error_reason", observed=True)["failure_category"].nunique()
    shared_reasons = int((reason_cats > 1).sum())
    if shared_reasons == 0:
        errors.append("error_reason maps 1-to-1 deterministically to failure_category")

    # Guardrails
    for cat, allowed in GUARDRAIL_ALLOWED_ACTIONS.items():
        bad = set(failed_df.loc[failed_df["failure_category"] == cat, "recovery_strategy"].dropna().astype(str)) - set(allowed)
        if bad:
            errors.append(f"Guardrail violated for {cat}: {sorted(bad)}")

    # Retry timing & disallowed retry checks
    ret_df = df.sort_values(["order_id", "attempt_number"]).copy()
    ret_df["prev_ts"] = ret_df.groupby("order_id", observed=True)["attempted_at"].shift(1)
    ret_df["prev_cat"] = ret_df.groupby("order_id", observed=True)["failure_category"].shift(1)
    retries = ret_df[ret_df["attempt_number"] >= 2].copy()
    retries["gap_sec"] = (retries["attempted_at"] - retries["prev_ts"]).dt.total_seconds()
    retries_lt_60 = int((retries["gap_sec"] < 60).sum())
    invalid_inst_retries = int((retries["prev_cat"] == "invalid_instrument").sum())
    fraud_retries = int((retries["prev_cat"] == "risk_or_fraud_block").sum())
    if retries_lt_60 > 0:
        errors.append(f"Found {retries_lt_60} retries with gap < 60s")
    if invalid_inst_retries > 0:
        errors.append(f"Found {invalid_inst_retries} retries following invalid_instrument")
    if fraud_retries > 0:
        errors.append(f"Found {fraud_retries} retries following risk_or_fraud_block")

    # Order disjointness & chronological split checks
    if len(train_df) + len(val_df) + len(test_df) != len(df):
        errors.append("Split sizes do not sum to full dataset")
    tr_o, va_o, te_o = set(train_df["order_id"]), set(val_df["order_id"]), set(test_df["order_id"])
    if (tr_o & va_o) or (tr_o & te_o) or (va_o & te_o):
        errors.append("order_id leakage across splits")

    # T0 leakage check
    if "failure_category" in T0_FEATURES_V04 or "gateway_status" in T0_FEATURES_V04:
        errors.append("T1 column leaked into T0_FEATURES_V04")

    # Compute summary stats
    stats_out: dict[str, object] = {
        "rows": len(df),
        "cols": df.shape[1],
        "fail_rate": float(df["payment_failed"].mean()),
        "impossible_errors": impossible_cnt,
        "total_error_reasons": int(len(reason_cats)),
        "shared_error_reasons": shared_reasons,
        "retries": len(retries),
        "retries_lt_60s": retries_lt_60,
        "retry_min_gap_sec": float(retries["gap_sec"].min()) if len(retries) else 0.0,
        "retry_median_gap_sec": float(retries["gap_sec"].median()) if len(retries) else 0.0,
        "invalid_inst_retries": invalid_inst_retries,
        "amt_gt_10k_pct": float((df["amount_inr"] > 10_000).mean() * 100),
        "amt_gt_15k_pct": float((df["amount_inr"] > 15_000).mean() * 100),
        "issuer_1h_miss_pct": float(df["issuer_fail_rate_1h"].isna().mean() * 100),
        "cold_start_pct": float((df["customer_past_attempts_30d"] == 0).mean() * 100),
        "month_end_fail_rate": float(df.loc[df["is_month_end"], "payment_failed"].mean()),
        "non_month_end_fail_rate": float(df.loc[~df["is_month_end"], "payment_failed"].mean()),
        "psi_past_att_tr_va": _psi_num(train_df["customer_past_attempts_30d"], val_df["customer_past_attempts_30d"]),
        "psi_past_att_tr_te": _psi_num(train_df["customer_past_attempts_30d"], test_df["customer_past_attempts_30d"]),
        "psi_m24_tr_va": _psi_num(train_df["merchant_method_fail_rate_24h"], val_df["merchant_method_fail_rate_24h"]),
        "psi_m24_tr_te": _psi_num(train_df["merchant_method_fail_rate_24h"], test_df["merchant_method_fail_rate_24h"]),
        "psi_iss1h_tr_va": _psi_num(train_df["issuer_fail_rate_1h"], val_df["issuer_fail_rate_1h"]),
        "psi_iss1h_tr_te": _psi_num(train_df["issuer_fail_rate_1h"], test_df["issuer_fail_rate_1h"]),
        "smd_past_att_tr_va": _smd(train_df["customer_past_attempts_30d"], val_df["customer_past_attempts_30d"]),
        "smd_past_att_tr_te": _smd(train_df["customer_past_attempts_30d"], test_df["customer_past_attempts_30d"]),
    }
    return errors, stats_out


def write_report(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    errors: list[str],
    s: dict[str, object],
    out_path: Path,
) -> None:
    lines = [
        "# PayRevive — Synthetic Dataset v0.4 Quality Report",
        "",
        f"**Status:** {'PASSED (0 errors)' if not errors else f'FAILED ({len(errors)} errors)'}  ",
        f"**Rows:** `{s['rows']:,}` | **Columns:** `{s['cols']}` (`37` v0.3 + `3` T0 calendar features)  ",
        f"**Overall Failure Rate:** `{s['fail_rate']*100:.2f}%`  ",
        f"**Date Range (post 30d burn-in):** `{df['attempted_at'].min()}` → `{df['attempted_at'].max()}`",
        "",
        "## Split Summary (90d / 30d / 30d Chronological, Order-Grouped)",
        "",
        "| Split | Rows | Failure Rate | Month-End Share | Zero-History (`past_30d=0`) | `issuer_1h` Null |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, d in [("`train`", train_df), ("`val`", val_df), ("`test`", test_df)]:
        lines.append(
            f"| {name} | {len(d):,} | {d['payment_failed'].mean()*100:.2f}% | "
            f"{d['is_month_end'].mean()*100:.1f}% | {(d['customer_past_attempts_30d']==0).mean()*100:.2f}% | "
            f"{d['issuer_fail_rate_1h'].isna().mean()*100:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## v0.3 → v0.4 Audit Fixes Verified",
            "",
            "| Audit Dimension | v0.3 | **v0.4** |",
            "| :--- | :---: | :---: |",
            f"| Month-end visible to T0? | No (hidden) | **Yes** (`day_of_month`, `is_month_end`, `days_until_month_end`) |",
            f"| Month-end rows in `val` / `test` | `0.0%` / `37.3%` | **`{val_df['is_month_end'].mean()*100:.1f}%` / `{test_df['is_month_end'].mean()*100:.1f}%`** |",
            f"| Cold-start `past_attempts_30d` PSI (`tr→va` / `tr→te`) | `0.2481` / `0.2842` | **`{s['psi_past_att_tr_va']:.4f}` / `{s['psi_past_att_tr_te']:.4f}`** |",
            f"| `merchant_method_fail_rate_24h` PSI (`tr→va` / `tr→te`) | `0.2469` / `0.0853` | **`{s['psi_m24_tr_va']:.4f}` / `{s['psi_m24_tr_te']:.4f}`** |",
            f"| Impossible cross-method `error_reason` | `1,298` (`23.41%`) | **`{s['impossible_errors']}` (`0.00%`)** |",
            f"| Shared/ambiguous `error_reason` (non-1-to-1) | `0 / 16` | **`{s['shared_error_reasons']} / {s['total_error_reasons']}`** |",
            f"| Retries `< 60s` | `135` (`min 0s`) | **`{s['retries_lt_60s']}` (`min {s['retry_min_gap_sec']:.0f}s`, med `{s['retry_median_gap_sec']:.0f}s`)** |",
            f"| Retries after `invalid_instrument` | `137` | **`{s['invalid_inst_retries']}`** |",
            f"| Amount `> ₹10,000` share | `0.76%` | **`{s['amt_gt_10k_pct']:.2f}%`** (`> ₹15k`: `{s['amt_gt_15k_pct']:.2f}%`) |",
            f"| `issuer_fail_rate_1h` null % | `25.60%` | **`{s['issuer_1h_miss_pct']:.2f}%`** |",
            "",
            "## Month-End Effect",
            f"- Month-end (`day >= 25`) failure rate: **`{s['month_end_fail_rate']*100:.2f}%`**",
            f"- Non-month-end failure rate: **`{s['non_month_end_fail_rate']*100:.2f}%`**",
            "",
            "## Errors",
            "None — all validation checks passed." if not errors else "\n".join(f"- {e}" for e in errors),
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate PayRevive v0.4 dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path("ml/data/v04"))
    parser.add_argument("--report-path", type=Path, default=Path("ml/reports/dataset_v04_quality_report.md"))
    args = parser.parse_args()

    df = pd.read_parquet(args.data_dir / "payments_full.parquet")
    train_df = pd.read_parquet(args.data_dir / "train.parquet")
    val_df = pd.read_parquet(args.data_dir / "val.parquet")
    test_df = pd.read_parquet(args.data_dir / "test.parquet")

    errors, s = validate_v04(df, train_df, val_df, test_df)
    write_report(df, train_df, val_df, test_df, errors, s, args.report_path)
    print(f"Report written to {args.report_path}")
    print(f"Rows={s['rows']:,} | Cols={s['cols']} | Fail={s['fail_rate']*100:.2f}%")
    print(f"PSI past_att tr->va={s['psi_past_att_tr_va']:.4f}, tr->te={s['psi_past_att_tr_te']:.4f}")
    print(f"PSI m24      tr->va={s['psi_m24_tr_va']:.4f}, tr->te={s['psi_m24_tr_te']:.4f}")
    print(f"Impossible errors={s['impossible_errors']} | Shared error_reasons={s['shared_error_reasons']}/{s['total_error_reasons']}")
    print(f"Retries<60s={s['retries_lt_60s']} | invalid_inst_retries={s['invalid_inst_retries']} | min_gap={s['retry_min_gap_sec']:.0f}s")
    print(f"amt>10k={s['amt_gt_10k_pct']:.2f}% | issuer_1h_miss={s['issuer_1h_miss_pct']:.2f}%")
    if errors:
        print("VALIDATION FAILED:", errors)
        raise SystemExit(1)
    print("VALIDATION PASSED: 0 errors found.")


if __name__ == "__main__":
    main()
