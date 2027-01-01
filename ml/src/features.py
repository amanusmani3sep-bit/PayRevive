"""Reusable T0 preprocessing pipeline, domain feature engineering, and leakage guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import ID_COLUMNS, T0_FEATURES, T1_COLUMNS, T2_COLUMNS, TIMESTAMP_COLUMNS

TARGET_COL = "payment_failed"

NUMERIC_FEATURES: list[str] = [
    "amount_inr",
    "attempt_number",
    "order_hour",
    "order_day_of_week",
    "customer_tenure_days",
    "customer_past_attempts_30d",
    "customer_past_fail_rate_30d",
    "merchant_method_fail_rate_24h",
    "issuer_fail_rate_1h",
]

CATEGORICAL_FEATURES: list[str] = [
    "currency",
    "payment_method",
    "card_network",
    "card_type",
    "issuer_bank",
    "device_type",
]

BOOLEAN_FEATURES: list[str] = [
    "is_international",
    "is_recurring",
    "is_weekend",
]

# Derived domain features produced inside T0FeatureEngineer (all strictly T0)
ENGINEERED_NUMERIC_FEATURES: list[str] = [
    "amount_log1p",
    "amount_to_method_median",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "issuer_minus_method_fail_rate",
    "expected_past_failures_30d",
]

ENGINEERED_FLAG_FEATURES: list[str] = [
    "is_high_value_upi",
    "is_high_value_wallet",
    "is_evening_peak",
    "is_late_night",
    "is_new_customer",
    "is_retry",
    "card_mobile_flag",
    "netbanking_weekend_flag",
    "intl_high_amt_flag",
    "new_cust_high_amt_flag",
    "recurring_risk_flag",
]

# Explicit blocklist: must NEVER enter Payment Failure Prediction (T0)
BANNED_FOR_T0: set[str] = set(ID_COLUMNS + TIMESTAMP_COLUMNS + T1_COLUMNS + T2_COLUMNS)


def assert_no_leakage(feature_columns: list[str]) -> None:
    """Raise ValueError if any banned post-payment, recovery, or ID column is present."""
    leaked = sorted(set(feature_columns) & BANNED_FOR_T0)
    if leaked:
        raise ValueError(
            f"Data leakage detected! Banned column(s) in T0 features: {leaked}"
        )


class T0FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add leak-free T0 domain interactions & training-fit relative amount ratios.

    Fitted ONLY on training data so method-level median amounts never leak val/test info.
    """

    def __init__(self) -> None:
        self.method_medians_: dict[str, float] = {}
        self.global_median_amount_: float = 1000.0

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> T0FeatureEngineer:
        assert_no_leakage(list(X.columns))
        amt = pd.to_numeric(X["amount_inr"], errors="coerce")
        self.global_median_amount_ = float(np.nanmedian(amt)) if len(amt) else 1000.0
        method = X["payment_method"].astype(str)
        tmp = pd.DataFrame({"payment_method": method, "amount_inr": amt})
        self.method_medians_ = (
            tmp.groupby("payment_method")["amount_inr"].median().dropna().to_dict()
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        amt = pd.to_numeric(out["amount_inr"], errors="coerce").fillna(
            self.global_median_amount_
        )
        method = out["payment_method"].astype(str)
        device = out["device_type"].astype(str)
        hour = pd.to_numeric(out["order_hour"], errors="coerce").fillna(12.0)
        dow = pd.to_numeric(out["order_day_of_week"], errors="coerce").fillna(0.0)
        tenure = pd.to_numeric(out["customer_tenure_days"], errors="coerce").fillna(90.0)
        attempts = pd.to_numeric(out["attempt_number"], errors="coerce").fillna(1.0)
        past_att = pd.to_numeric(
            out["customer_past_attempts_30d"], errors="coerce"
        ).fillna(0.0)
        past_fail = pd.to_numeric(
            out["customer_past_fail_rate_30d"], errors="coerce"
        ).fillna(0.0)
        is_intl = out["is_international"].fillna(False).astype(bool)
        is_recur = out["is_recurring"].fillna(False).astype(bool)
        is_wknd = out["is_weekend"].fillna(False).astype(bool)

        method_med = method.map(self.method_medians_).fillna(self.global_median_amount_)
        out["amount_log1p"] = np.log1p(np.clip(amt, a_min=0.0, a_max=None))
        out["amount_to_method_median"] = amt / np.clip(method_med, a_min=1.0, a_max=None)

        out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

        iss_rate = pd.to_numeric(out["issuer_fail_rate_1h"], errors="coerce")
        m_rate = pd.to_numeric(out["merchant_method_fail_rate_24h"], errors="coerce")
        out["issuer_minus_method_fail_rate"] = iss_rate - m_rate
        out["expected_past_failures_30d"] = past_att * past_fail

        out["is_high_value_upi"] = ((method == "upi") & (amt > 5000.0)).astype(float)
        out["is_high_value_wallet"] = ((method == "wallet") & (amt > 3000.0)).astype(float)
        out["is_evening_peak"] = ((hour >= 19) & (hour <= 22)).astype(float)
        out["is_late_night"] = ((hour >= 1) & (hour <= 5)).astype(float)
        out["is_new_customer"] = (tenure < 30).astype(float)
        out["is_retry"] = (attempts >= 2).astype(float)
        out["card_mobile_flag"] = ((method == "card") & (device == "mobile")).astype(float)
        out["netbanking_weekend_flag"] = ((method == "netbanking") & is_wknd).astype(float)
        out["intl_high_amt_flag"] = (is_intl & (amt > 5000.0)).astype(float)
        out["new_cust_high_amt_flag"] = ((tenure < 30) & (amt > 3000.0)).astype(float)
        out["recurring_risk_flag"] = is_recur.astype(float)
        return out


def select_t0_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Extract leak-free T0 feature matrix X and binary target y."""
    assert_no_leakage(T0_FEATURES)
    X = df[T0_FEATURES].copy()

    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("object").where(X[col].notna(), other=np.nan)
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    for col in BOOLEAN_FEATURES:
        X[col] = X[col].astype("bool")

    y = df[TARGET_COL].astype(int).to_numpy()
    return X, y


def build_preprocessor(scale_numeric: bool = False) -> Pipeline:
    """Build reusable T0 feature-engineering + ColumnTransformer pipeline."""
    num_cols = NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    flag_cols = BOOLEAN_FEATURES + ENGINEERED_FLAG_FEATURES
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    flag_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
            ("flag", flag_pipeline, flag_cols),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("engineer", T0FeatureEngineer()),
            ("columns", transformer),
        ]
    )


def risk_band_from_prob(prob: float) -> str:
    """Map predicted failure probability to canonical risk band from docs/ml_schema.md."""
    if prob < 0.20:
        return "low"
    if prob < 0.50:
        return "medium"
    return "high"
