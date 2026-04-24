# Feature Dictionary & Model Documentation
## Identity Fraud Detection and Risk Scoring System

**Version:** 1.0  
**Status:** Production-Ready  
**Last Updated:** April 2026

---

## 1. Overview

This system ingests consumer application data from PostgreSQL across three signal domains — **behavioural**, **demographic**, and **transactional** — engineers composite risk features, trains an XGBoost classifier, and produces a calibrated fraud probability score (0–1) and risk bucket label for each identity.

---

## 2. Labelling Decision

| Decision | Rationale |
|----------|-----------|
| `is_fraud = 1` | Identity confirmed as fraudulent via post-hoc investigation (chargebacks filed, identity theft confirmed, application rejected after manual review) |
| `is_fraud = 0` | Identity passed all verification checks and had no adverse events within 12 months of application |
| Exclusion window | Records flagged but not confirmed within 90 days are excluded from training to avoid noisy labels |
| Minimum history | Identities with fewer than 30 days of transactional history are excluded |

**Class imbalance:** ~6% fraud rate in raw training data. Addressed via SMOTE (minority over-sampling to 30% ratio) rather than cost-sensitive weighting, to preserve decision-boundary shape.

---

## 3. Raw Feature Definitions

### 3.1 Behavioural Features

| Feature | Type | Description | Source Table |
|---------|------|-------------|--------------|
| `login_attempts_30d` | int | Total login attempts in last 30 days | `behavioural_log` |
| `failed_logins_30d` | int | Failed login attempts in last 30 days | `behavioural_log` |
| `devices_used_30d` | int | Distinct device fingerprints seen in 30 days | `behavioural_log` |
| `ip_countries_30d` | int | Distinct countries from which logins originated | `behavioural_log` |
| `avg_session_duration_min` | float | Mean authenticated session length (minutes) | `behavioural_log` |
| `account_age_days` | int | Days since account creation | `consumer_applications` |
| `password_changes_90d` | int | Number of password resets in 90 days | `behavioural_log` |
| `unusual_hour_logins` | int | Logins occurring between 01:00–05:00 local time | `behavioural_log` |

### 3.2 Demographic Features

| Feature | Type | Description | Notes |
|---------|------|-------------|-------|
| `age` | int | Applicant age in years | Min 18 enforced |
| `state_code` | int | US state (integer-encoded 1–50) | Ordinal |
| `income_band` | int | Stated annual income band (1=<$20k … 6=$150k+) | Self-reported |
| `employment_status` | int | 1=Employed, 2=Self-employed, 3=Unemployed, 4=Retired | |
| `credit_score_band` | int | 1=Poor (<580) … 7=Exceptional (>800) | Bureau pull |
| `housing_status` | int | 1=Owner, 2=Renter, 3=With family, 4=Other | Self-reported |
| `years_at_address` | int | Years at current residential address | |

### 3.3 Transactional Features

| Feature | Type | Description | Source Table |
|---------|------|-------------|--------------|
| `txn_count_30d` | int | Total transactions in last 30 days | `transaction_summary` |
| `txn_amount_30d` | float | Total spend ($) in last 30 days | `transaction_summary` |
| `txn_amount_max_30d` | float | Maximum single transaction ($) in last 30 days | `transaction_summary` |
| `txn_distinct_merchants_30d` | int | Unique merchant IDs in last 30 days | `transaction_summary` |
| `chargeback_count_12m` | int | Chargebacks filed in last 12 months | `transaction_summary` |
| `cash_advance_count_6m` | int | Cash advances in last 6 months | `transaction_summary` |
| `international_txn_pct` | float | Fraction of transactions processed internationally [0–1] | `transaction_summary` |
| `high_risk_merchant_count_30d` | int | Transactions at merchants in high-risk MCC codes | `transaction_summary` |

---

## 4. Engineered Feature Definitions

| Feature | Formula | Interpretation |
|---------|---------|----------------|
| `failed_login_rate` | `failed_logins_30d / login_attempts_30d` (clipped 0–1) | High values indicate credential stuffing or repeated failed access |
| `device_diversity_score` | `(devices_used_30d / account_age_days) × 365` (clipped 0–10) | Flags account takeovers — new accounts with many devices are high risk |
| `geo_risk_score` | `ip_countries_30d × 0.6 + international_txn_pct × 10 × 0.4` | Combined geographic anomaly signal |
| `behavioural_risk_composite` | z-score sum of `failed_login_rate`, `device_diversity_score`, `unusual_hour_logins`, `password_changes_90d` | Summary behavioural risk index |
| `txn_velocity_score` | `(txn_count_30d / account_age_days) × 30` (clipped 0–50) | Rapid transaction ramp-up relative to account maturity |
| `chargeback_rate` | `chargeback_count_12m / txn_count_30d` (clipped 0–1) | Historical dispute rate |
| `avg_txn_amount` | `txn_amount_30d / txn_count_30d` | Average spend per transaction |
| `txn_concentration` | `txn_amount_max_30d / txn_amount_30d` (clipped 0–1) | High value = spend dominated by a single large transaction (spike) |
| `income_txn_ratio` | `txn_amount_30d / (income_band × 1000)` (clipped 0–20) | Spend relative to stated income — disproportionate spend is a fraud signal |

---

## 5. Model Assumptions

1. **Stationarity:** Feature distributions are assumed stable over 12-month training windows. Model should be retrained quarterly or on distribution shift detection.
2. **Label completeness:** The training label reflects post-hoc confirmed fraud. Early-stage fraud in the last 60 days may be unlabelled (right-censoring).
3. **Feature independence from target:** All features are computed from data available **at application time**. No look-ahead leakage.
4. **Missing data:** ~3% missingness handled via median imputation fitted on training data. High missingness (>20% for a given record) should trigger a manual review flag.
5. **SMOTE assumptions:** Synthetic minority samples are generated in feature space. This can introduce noise near class boundaries; threshold tuning on real validation data mitigates this.

---

## 6. Model Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `n_estimators` | 400 | Early stopping prevents overfitting |
| `max_depth` | 5 | Controls tree complexity; tuned to avoid memorisation |
| `learning_rate` | 0.05 | Conservative; paired with 400 trees |
| `subsample` | 0.8 | Row subsampling for variance reduction |
| `colsample_bytree` | 0.8 | Feature subsampling |
| `min_child_weight` | 3 | Minimum leaf node weight; regularises on minority class |
| `eval_metric` | `aucpr` | Optimised for precision-recall, not accuracy |

---

## 7. Risk Bucket Definitions

| Bucket | Score Range | Recommended Action |
|--------|-------------|-------------------|
| LOW | 0.00 – 0.25 | Auto-approve; standard monitoring |
| MEDIUM | 0.25 – 0.55 | Approve with enhanced monitoring; consider step-up auth |
| HIGH | 0.55 – 0.80 | Manual review required before approval |
| CRITICAL | 0.80 – 1.00 | Auto-decline or immediate escalation to fraud ops team |

---

## 8. Performance Targets (Production SLA)

| Metric | Minimum Target | Retrain Trigger |
|--------|---------------|-----------------|
| AUC-ROC | ≥ 0.90 | < 0.87 |
| AUC-PR | ≥ 0.60 | < 0.55 |
| Fraud Recall | ≥ 0.75 | < 0.70 |
| Fraud Precision | ≥ 0.55 | < 0.45 |
| False Positive Rate | ≤ 0.08 | > 0.12 |

---

## 9. Audit Trail

Every scoring run produces:
- **Scored CSV** (`outputs/scored_<run_id>.csv`): one row per identity with `fraud_score`, `fraud_flag`, `risk_bucket`, `scoring_run_id`, `scored_at`
- **Manifest JSON** (`outputs/manifest_<run_id>.json`): record count, schema, model run ID
- **Audit log** (`logs/audit_<run_id>.json`): full scoring run metadata, model lineage, S3 locations

Both are uploaded to `s3://<bucket>/scored_outputs/<YYYY/MM/DD>/`.

---

## 10. Retraining Protocol

1. Pull last 12 months of confirmed-fraud labelled data from PostgreSQL
2. Run `python main.py` — pipeline auto-trains, evaluates, and saves artefacts
3. Validate new model metrics against production SLA targets (Section 8)
4. If targets met, update `LATEST_MODEL_PATH` in deployment config
5. Archive previous model artefact to `s3://<bucket>/models/archived/`
6. Log retraining event in model registry with metrics delta
