# Identity Fraud Detection and Risk Scoring System

## Project Structure

```
fraud_detection/
├── config.py                  # Central config (DB, S3, model params, feature lists)
├── data_ingestion.py          # PostgreSQL reader + synthetic data fallback
├── feature_engineering.py     # Imputation, derived features, scaling
├── train.py                   # XGBoost training with SMOTE + threshold tuning
├── evaluate.py                # AUC-ROC, PR curves, feature importance, dashboard
├── score.py                   # Batch scoring, S3 upload, audit logging
├── main.py                    # Pipeline orchestrator
├── requirements.txt           # Python dependencies
├── docs/
│   └── feature_dictionary.md  # Feature definitions, labelling decisions, model assumptions
├── models/                    # Serialised model artefacts (.pkl) + metrics (.json)
├── outputs/                   # Scored CSVs, manifests, pipeline summaries
├── logs/                      # JSON audit logs per scoring run
└── plots/                     # All evaluation plots (PNG)
```

## Quickstart

```bash
pip install -r requirements.txt

# Full pipeline: train → evaluate → score
python main.py

# Score-only with existing model
python main.py --score-only --model models/fraud_model_<run_id>.pkl
```

## Environment Variables (Production)

```bash
PG_HOST=your-postgres-host
PG_PORT=5432
PG_DATABASE=fraud_db
PG_USER=fraud_user
PG_PASSWORD=secret

S3_BUCKET=your-s3-bucket
AWS_REGION=us-east-1
```

## Pipeline Phases

1. **Data Ingestion** — reads from PostgreSQL (falls back to synthetic data in dev)
2. **Feature Engineering** — imputation + 9 engineered features + StandardScaler
3. **Training** — stratified 70/10/20 split → SMOTE → XGBoost → threshold tuning
4. **Evaluation** — AUC-ROC, AUC-PR, confusion matrix, 7 diagnostic plots
5. **Scoring** — batch inference → risk buckets → CSV → S3 → JSON audit log
