"""
config.py — Central configuration for the Identity Fraud Detection System.
All environment-specific settings, thresholds, and feature definitions live here.
"""

import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
MODEL_DIR  = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
LOG_DIR    = BASE_DIR / "logs"
PLOT_DIR   = BASE_DIR / "plots"
DOCS_DIR   = BASE_DIR / "docs"

# ── PostgreSQL (override with env vars in production) ─────────────────────
DB_CONFIG = {
    "host":     os.getenv("PG_HOST",     "localhost"),
    "port":     int(os.getenv("PG_PORT", "5432")),
    "database": os.getenv("PG_DATABASE", "fraud_db"),
    "user":     os.getenv("PG_USER",     "fraud_user"),
    "password": os.getenv("PG_PASSWORD", "secret"),
}

# ── AWS S3 ────────────────────────────────────────────────────────────────
S3_BUCKET        = os.getenv("S3_BUCKET",        "fraud-detection-outputs")
S3_PREFIX_SCORES = os.getenv("S3_PREFIX_SCORES",  "scored_outputs/")
S3_PREFIX_MODELS = os.getenv("S3_PREFIX_MODELS",  "models/")
AWS_REGION       = os.getenv("AWS_REGION",        "us-east-1")

# ── Model ─────────────────────────────────────────────────────────────────
RANDOM_SEED        = 42
TEST_SIZE          = 0.20
VALIDATION_SIZE    = 0.10          # fraction of training set
TARGET_COLUMN      = "is_fraud"
FRAUD_POSITIVE_LABEL = 1

# SMOTE over-sampling ratio for minority class
SMOTE_SAMPLING_STRATEGY = 0.3     # fraud:legit ratio after resampling

# Threshold tuning — optimise F1 on the minority class
THRESHOLD_SEARCH_STEP = 0.01
DEFAULT_DECISION_THRESHOLD = 0.35  # set after threshold tuning in train.py

# XGBoost hyper-parameters (tuned via cross-validation)
XGB_PARAMS = {
    "n_estimators":       400,
    "max_depth":          5,
    "learning_rate":      0.05,
    "subsample":          0.8,
    "colsample_bytree":   0.8,
    "min_child_weight":   3,
    "gamma":              0.1,
    "reg_alpha":          0.1,
    "reg_lambda":         1.0,
    "scale_pos_weight":   1,       # handled via SMOTE; keep at 1
    "use_label_encoder":  False,
    "eval_metric":        "aucpr",
    "random_state":       RANDOM_SEED,
    "n_jobs":             -1,
}

# ── Risk Buckets (applied post-scoring) ───────────────────────────────────
RISK_BUCKETS = {
    "LOW":     (0.00, 0.25),
    "MEDIUM":  (0.25, 0.55),
    "HIGH":    (0.55, 0.80),
    "CRITICAL":(0.80, 1.01),
}

# ── Feature groups (used in feature_engineering.py & docs) ───────────────
BEHAVIORAL_FEATURES = [
    "login_attempts_30d",
    "failed_logins_30d",
    "devices_used_30d",
    "ip_countries_30d",
    "avg_session_duration_min",
    "account_age_days",
    "password_changes_90d",
    "unusual_hour_logins",
]

DEMOGRAPHIC_FEATURES = [
    "age",
    "state_code",
    "income_band",
    "employment_status",
    "credit_score_band",
    "housing_status",
    "years_at_address",
]

TRANSACTIONAL_FEATURES = [
    "txn_count_30d",
    "txn_amount_30d",
    "txn_amount_max_30d",
    "txn_distinct_merchants_30d",
    "chargeback_count_12m",
    "cash_advance_count_6m",
    "international_txn_pct",
    "high_risk_merchant_count_30d",
]

ALL_RAW_FEATURES = BEHAVIORAL_FEATURES + DEMOGRAPHIC_FEATURES + TRANSACTIONAL_FEATURES

# Engineered feature names (added in feature_engineering.py)
ENGINEERED_FEATURES = [
    "failed_login_rate",
    "device_diversity_score",
    "txn_velocity_score",
    "chargeback_rate",
    "geo_risk_score",
    "income_txn_ratio",
    "behavioural_risk_composite",
]
