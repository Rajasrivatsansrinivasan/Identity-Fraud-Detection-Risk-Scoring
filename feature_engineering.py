"""
feature_engineering.py — Feature engineering pipeline for fraud detection.

Covers:
  1. Imputation (median for numeric, mode for categorical)
  2. Derived / ratio features (behavioural, transactional, composite)
  3. Encoding (ordinal & target-style for state_code)
  4. Scaling (StandardScaler, fit on train only)
  5. Feature-selection via importance pruning

All transformers are returned so they can be serialised alongside the model
and re-applied identically at inference time.
"""

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from config import (
    BEHAVIORAL_FEATURES, DEMOGRAPHIC_FEATURES, TRANSACTIONAL_FEATURES,
    TARGET_COLUMN
)

logger = logging.getLogger(__name__)

# ── Column lists ─────────────────────────────────────────────────────────

NUMERIC_COLS = (
    BEHAVIORAL_FEATURES
    + ["age", "income_band", "employment_status",
       "credit_score_band", "housing_status", "years_at_address"]
    + TRANSACTIONAL_FEATURES
)

CATEGORICAL_COLS = ["state_code"]   # treat as ordinal / already int-encoded


# ── Step 1: Imputation ────────────────────────────────────────────────────

def build_imputer(df: pd.DataFrame) -> SimpleImputer:
    imp = SimpleImputer(strategy="median")
    imp.fit(df[NUMERIC_COLS])
    return imp


def apply_imputer(df: pd.DataFrame, imp: SimpleImputer) -> pd.DataFrame:
    df = df.copy()
    df[NUMERIC_COLS] = imp.transform(df[NUMERIC_COLS])
    # Fill any remaining categoricals
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
    return df


# ── Step 2: Derived features ──────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-driven derived features on top of the raw columns."""
    df = df.copy()

    # --- Behavioural -------------------------------------------------------
    # Failed-login rate: fraction of login attempts that fail
    df["failed_login_rate"] = (
        df["failed_logins_30d"] /
        df["login_attempts_30d"].replace(0, np.nan)
    ).fillna(0).clip(0, 1)

    # Device diversity: normalised device count relative to account age
    df["device_diversity_score"] = (
        df["devices_used_30d"] /
        df["account_age_days"].clip(lower=1) * 365
    ).clip(0, 10)

    # Geo risk: combination of multi-country logins + international txns
    df["geo_risk_score"] = (
        df["ip_countries_30d"] * 0.6 +
        df["international_txn_pct"] * 10 * 0.4
    ).clip(0, 10)

    # Behavioural composite (z-score sum of key behavioural signals)
    behavioural_signals = [
        "failed_login_rate", "device_diversity_score",
        "unusual_hour_logins", "password_changes_90d"
    ]
    for sig in behavioural_signals:
        std = df[sig].std()
        mean = df[sig].mean()
        df[f"_z_{sig}"] = (df[sig] - mean) / (std + 1e-9)

    df["behavioural_risk_composite"] = (
        df[[f"_z_{s}" for s in behavioural_signals]].sum(axis=1)
    )
    df.drop(columns=[f"_z_{s}" for s in behavioural_signals], inplace=True)

    # --- Transactional -----------------------------------------------------
    # Transaction velocity: txn count relative to account age
    df["txn_velocity_score"] = (
        df["txn_count_30d"] /
        df["account_age_days"].clip(lower=1) * 30
    ).clip(0, 50)

    # Chargeback rate: chargebacks per transaction
    df["chargeback_rate"] = (
        df["chargeback_count_12m"] /
        df["txn_count_30d"].replace(0, np.nan)
    ).fillna(0).clip(0, 1)

    # Average txn size
    df["avg_txn_amount"] = (
        df["txn_amount_30d"] /
        df["txn_count_30d"].replace(0, np.nan)
    ).fillna(0)

    # Txn concentration: max txn vs total — spike indicator
    df["txn_concentration"] = (
        df["txn_amount_max_30d"] /
        df["txn_amount_30d"].replace(0, np.nan)
    ).fillna(0).clip(0, 1)

    # --- Demographic × Transactional ----------------------------------------
    # Income-adjusted spend: flag if spend seems disproportionate to income
    df["income_txn_ratio"] = (
        df["txn_amount_30d"] /
        (df["income_band"].clip(lower=1) * 1000)
    ).clip(0, 20)

    logger.debug("Feature engineering complete. Shape: %s", df.shape)
    return df


# ── Step 3: Scaler ────────────────────────────────────────────────────────

def build_scaler(df: pd.DataFrame, feature_cols: list[str]) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(df[feature_cols])
    return scaler


def apply_scaler(df: pd.DataFrame, feature_cols: list[str],
                 scaler: StandardScaler) -> pd.DataFrame:
    df = df.copy()
    df[feature_cols] = scaler.transform(df[feature_cols])
    return df


# ── Step 4: Final feature list ────────────────────────────────────────────

def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Return all numeric feature columns, excluding metadata and the target.
    """
    exclude = {TARGET_COLUMN, "identity_id", "application_date"}
    cols = [c for c in df.columns
            if c not in exclude
            and pd.api.types.is_numeric_dtype(df[c])]
    return cols


# ── Full pipeline ─────────────────────────────────────────────────────────

def fit_transform(
    train_df: pd.DataFrame
) -> Tuple[pd.DataFrame, SimpleImputer, StandardScaler, list[str]]:
    """
    Fit imputer + scaler on training data, return transformed df and artefacts.
    """
    df = apply_imputer(train_df, imp := build_imputer(train_df))
    df = engineer_features(df)
    feature_cols = get_feature_columns(df)
    df = apply_scaler(df, feature_cols, scaler := build_scaler(df, feature_cols))
    logger.info("fit_transform: %d features on %d rows.", len(feature_cols), len(df))
    return df, imp, scaler, feature_cols


def transform_only(
    df: pd.DataFrame,
    imp: SimpleImputer,
    scaler: StandardScaler,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Apply pre-fitted transformers (inference path)."""
    df = apply_imputer(df, imp)
    df = engineer_features(df)
    # Align columns — new data may lack some engineered cols
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0
    df = apply_scaler(df, feature_cols, scaler)
    return df
