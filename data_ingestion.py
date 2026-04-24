"""
data_ingestion.py — Synthetic data generator + PostgreSQL ingest layer.

In production this module reads directly from PostgreSQL via SQLAlchemy.
For local / CI runs it generates a realistic synthetic dataset so the full
pipeline can be exercised without a live database.
"""

import logging
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from config import (
    ALL_RAW_FEATURES, BEHAVIORAL_FEATURES, DEMOGRAPHIC_FEATURES,
    TARGET_COLUMN, TRANSACTIONAL_FEATURES, DATA_DIR, DB_CONFIG
)

logger = logging.getLogger(__name__)

# ── Synthetic data generator ──────────────────────────────────────────────

def generate_synthetic_dataset(n_samples: int = 20_000, fraud_rate: float = 0.06,
                                random_seed: int = 42) -> pd.DataFrame:
    """
    Generate a labelled synthetic consumer application dataset.

    Fraud rate is intentionally low (~6%) to mimic real-world class imbalance.
    Fraudulent records are seeded with statistically distinct signal distributions
    so the model has learnable patterns.
    """
    rng = np.random.default_rng(random_seed)
    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    def _legit(n):
        return {
            # Behavioural
            "login_attempts_30d":       rng.integers(1, 15, n),
            "failed_logins_30d":        rng.integers(0, 3, n),
            "devices_used_30d":         rng.integers(1, 4, n),
            "ip_countries_30d":         rng.integers(1, 2, n),
            "avg_session_duration_min": rng.uniform(5, 45, n).round(1),
            "account_age_days":         rng.integers(180, 3650, n),
            "password_changes_90d":     rng.integers(0, 2, n),
            "unusual_hour_logins":      rng.integers(0, 3, n),
            # Demographic
            "age":                      rng.integers(22, 72, n),
            "state_code":               rng.integers(1, 51, n),   # encoded
            "income_band":              rng.integers(2, 6, n),    # 1=low … 6=high
            "employment_status":        rng.integers(1, 4, n),    # 1=employed …
            "credit_score_band":        rng.integers(3, 7, n),    # 1=poor … 7=excellent
            "housing_status":           rng.integers(1, 4, n),
            "years_at_address":         rng.integers(1, 20, n),
            # Transactional
            "txn_count_30d":            rng.integers(3, 40, n),
            "txn_amount_30d":           rng.uniform(50, 4000, n).round(2),
            "txn_amount_max_30d":       rng.uniform(30, 1200, n).round(2),
            "txn_distinct_merchants_30d": rng.integers(2, 20, n),
            "chargeback_count_12m":     rng.integers(0, 1, n),
            "cash_advance_count_6m":    rng.integers(0, 2, n),
            "international_txn_pct":    rng.uniform(0, 0.15, n).round(3),
            "high_risk_merchant_count_30d": rng.integers(0, 2, n),
        }

    def _fraud(n):
        return {
            # Behavioural — more failures, more devices, unusual hours
            "login_attempts_30d":       rng.integers(8, 60, n),
            "failed_logins_30d":        rng.integers(3, 20, n),
            "devices_used_30d":         rng.integers(3, 12, n),
            "ip_countries_30d":         rng.integers(2, 8, n),
            "avg_session_duration_min": rng.uniform(0.5, 8, n).round(1),
            "account_age_days":         rng.integers(1, 300, n),
            "password_changes_90d":     rng.integers(2, 8, n),
            "unusual_hour_logins":      rng.integers(3, 15, n),
            # Demographic — slightly younger, lower credit
            "age":                      rng.integers(18, 40, n),
            "state_code":               rng.integers(1, 51, n),
            "income_band":              rng.integers(1, 4, n),
            "employment_status":        rng.integers(1, 4, n),
            "credit_score_band":        rng.integers(1, 4, n),
            "housing_status":           rng.integers(1, 4, n),
            "years_at_address":         rng.integers(0, 5, n),
            # Transactional — spiky amounts, chargebacks, high-risk merchants
            "txn_count_30d":            rng.integers(20, 120, n),
            "txn_amount_30d":           rng.uniform(1000, 15000, n).round(2),
            "txn_amount_max_30d":       rng.uniform(500, 8000, n).round(2),
            "txn_distinct_merchants_30d": rng.integers(10, 50, n),
            "chargeback_count_12m":     rng.integers(1, 6, n),
            "cash_advance_count_6m":    rng.integers(1, 8, n),
            "international_txn_pct":    rng.uniform(0.2, 0.9, n).round(3),
            "high_risk_merchant_count_30d": rng.integers(2, 15, n),
        }

    legit_df = pd.DataFrame(_legit(n_legit))
    legit_df[TARGET_COLUMN] = 0

    fraud_df = pd.DataFrame(_fraud(n_fraud))
    fraud_df[TARGET_COLUMN] = 1

    df = pd.concat([legit_df, fraud_df], ignore_index=True)
    df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    # Add identity metadata
    df.insert(0, "identity_id", [str(uuid.uuid4()) for _ in range(len(df))])
    df["application_date"] = [
        datetime(2024, 1, 1) + timedelta(days=int(d))
        for d in rng.integers(0, 365, len(df))
    ]

    # Inject ~3% missing values into a subset of columns (realistic)
    for col in ["credit_score_band", "income_band", "avg_session_duration_min",
                "years_at_address", "txn_amount_30d"]:
        mask = rng.random(len(df)) < 0.03
        df.loc[mask, col] = np.nan

    logger.info(
        "Synthetic dataset generated: %d rows | fraud=%.1f%%",
        len(df), df[TARGET_COLUMN].mean() * 100
    )
    return df


# ── PostgreSQL reader ─────────────────────────────────────────────────────

def read_from_postgres(query: str | None = None) -> pd.DataFrame:
    """
    Pull consumer application data from PostgreSQL.
    Falls back to synthetic data if the DB is unreachable (dev mode).
    """
    try:
        from sqlalchemy import create_engine, text

        cfg = DB_CONFIG
        engine = create_engine(
            f"postgresql+psycopg2://{cfg['user']}:{cfg['password']}"
            f"@{cfg['host']}:{cfg['port']}/{cfg['database']}",
            connect_args={"connect_timeout": 5},
        )
        default_query = """
            SELECT
                ca.identity_id,
                ca.application_date,
                -- behavioural
                bl.login_attempts_30d,
                bl.failed_logins_30d,
                bl.devices_used_30d,
                bl.ip_countries_30d,
                bl.avg_session_duration_min,
                bl.account_age_days,
                bl.password_changes_90d,
                bl.unusual_hour_logins,
                -- demographic
                dm.age,
                dm.state_code,
                dm.income_band,
                dm.employment_status,
                dm.credit_score_band,
                dm.housing_status,
                dm.years_at_address,
                -- transactional
                tx.txn_count_30d,
                tx.txn_amount_30d,
                tx.txn_amount_max_30d,
                tx.txn_distinct_merchants_30d,
                tx.chargeback_count_12m,
                tx.cash_advance_count_6m,
                tx.international_txn_pct,
                tx.high_risk_merchant_count_30d,
                -- label
                ca.is_fraud
            FROM consumer_applications ca
            JOIN behavioural_log bl   USING (identity_id)
            JOIN demographics dm      USING (identity_id)
            JOIN transaction_summary tx USING (identity_id)
            WHERE ca.application_date >= NOW() - INTERVAL '12 months'
        """
        sql = query or default_query
        with engine.connect() as conn:
            df = pd.read_sql(text(sql), conn)
        logger.info("Loaded %d rows from PostgreSQL.", len(df))
        return df

    except Exception as exc:
        logger.warning(
            "PostgreSQL unavailable (%s). Falling back to synthetic data.", exc
        )
        return generate_synthetic_dataset()


def load_data(use_synthetic: bool = True) -> pd.DataFrame:
    """Top-level entry point called by the pipeline."""
    if use_synthetic:
        return generate_synthetic_dataset()
    return read_from_postgres()
