"""
score.py — Batch scoring pipeline.

Given a model artefact and a DataFrame of consumer applications:
  1. Applies the saved feature pipeline (imputer + scaler)
  2. Generates fraud probability scores
  3. Assigns risk buckets (LOW / MEDIUM / HIGH / CRITICAL)
  4. Writes a scored CSV to local OUTPUT_DIR
  5. Uploads the CSV + audit manifest to AWS S3
  6. Writes a structured JSON audit log entry

Designed for scheduled batch runs (daily / hourly) and production hand-off.
"""

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict

import pandas as pd

from config import (
    OUTPUT_DIR, LOG_DIR, RISK_BUCKETS, S3_BUCKET,
    S3_PREFIX_SCORES, S3_PREFIX_MODELS, TARGET_COLUMN, AWS_REGION
)
from feature_engineering import transform_only

logger = logging.getLogger(__name__)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ── Risk bucketing ────────────────────────────────────────────────────────

def assign_risk_bucket(score: float) -> str:
    for label, (lo, hi) in RISK_BUCKETS.items():
        if lo <= score < hi:
            return label
    return "CRITICAL"


# ── Scoring ───────────────────────────────────────────────────────────────

def score_batch(
    df: pd.DataFrame,
    artefact: Dict,
    scoring_run_id: str | None = None,
) -> pd.DataFrame:
    """
    Apply the saved pipeline to a raw DataFrame and return a scored DataFrame.

    Returns the original DataFrame plus:
      - fraud_score     : float in [0, 1]
      - fraud_flag      : 1 if score >= threshold else 0
      - risk_bucket     : LOW / MEDIUM / HIGH / CRITICAL
      - scoring_run_id  : traceability tag
    """
    scoring_run_id = scoring_run_id or datetime.utcnow().strftime("%Y%m%d_%H%M%S_") + str(uuid.uuid4())[:8]

    model        = artefact["model"]
    imp          = artefact["imputer"]
    scaler       = artefact["scaler"]
    feature_cols = artefact["feature_cols"]
    threshold    = artefact["threshold"]

    # Feature transform (inference path — no target column required)
    eng = transform_only(df, imp, scaler, feature_cols)

    # Score
    probs = model.predict_proba(eng[feature_cols])[:, 1]
    flags = (probs >= threshold).astype(int)

    scored = df.copy()
    scored["fraud_score"]    = probs.round(6)
    scored["fraud_flag"]     = flags
    scored["risk_bucket"]    = [assign_risk_bucket(p) for p in probs]
    scored["scoring_run_id"] = scoring_run_id
    scored["scored_at"]      = datetime.utcnow().isoformat()

    # Drop the label column from output if present (avoid leakage in reports)
    if TARGET_COLUMN in scored.columns:
        scored = scored.rename(columns={TARGET_COLUMN: "true_label"})

    logger.info(
        "[%s] Scored %d records | fraud_flags=%d (%.2f%%) | "
        "CRITICAL=%d | HIGH=%d | MEDIUM=%d | LOW=%d",
        scoring_run_id, len(scored),
        flags.sum(), flags.mean() * 100,
        (scored["risk_bucket"] == "CRITICAL").sum(),
        (scored["risk_bucket"] == "HIGH").sum(),
        (scored["risk_bucket"] == "MEDIUM").sum(),
        (scored["risk_bucket"] == "LOW").sum(),
    )
    return scored


# ── Local persistence ─────────────────────────────────────────────────────

def save_scored_output(scored: pd.DataFrame, scoring_run_id: str) -> Path:
    path = OUTPUT_DIR / f"scored_{scoring_run_id}.csv"
    scored.to_csv(path, index=False)
    logger.info("Scored output saved → %s", path)
    return path


# ── AWS S3 upload ─────────────────────────────────────────────────────────

def upload_to_s3(local_path: Path, s3_key: str) -> bool:
    """
    Upload a local file to S3.  Returns True on success, False if boto3 /
    credentials are unavailable (dev mode falls back gracefully).
    """
    try:
        import boto3
        from botocore.exceptions import BotoCoreError, ClientError

        s3 = boto3.client("s3", region_name=AWS_REGION)
        s3.upload_file(str(local_path), S3_BUCKET, s3_key)
        logger.info("Uploaded %s → s3://%s/%s", local_path.name, S3_BUCKET, s3_key)
        return True

    except ImportError:
        logger.warning("boto3 not installed; S3 upload skipped.")
        return False
    except Exception as exc:
        logger.warning("S3 upload failed (%s); file retained locally.", exc)
        return False


def upload_scored_outputs(local_path: Path, scoring_run_id: str,
                           manifest: dict) -> dict:
    """Upload scored CSV + JSON manifest to S3."""
    date_prefix = datetime.utcnow().strftime("%Y/%m/%d")
    s3_csv_key      = f"{S3_PREFIX_SCORES}{date_prefix}/{local_path.name}"
    s3_manifest_key = f"{S3_PREFIX_SCORES}{date_prefix}/manifest_{scoring_run_id}.json"

    # Write manifest locally then upload
    manifest_path = OUTPUT_DIR / f"manifest_{scoring_run_id}.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    csv_ok      = upload_to_s3(local_path, s3_csv_key)
    manifest_ok = upload_to_s3(manifest_path, s3_manifest_key)

    return {
        "s3_csv_key":      s3_csv_key if csv_ok      else None,
        "s3_manifest_key": s3_manifest_key if manifest_ok else None,
        "csv_uploaded":      csv_ok,
        "manifest_uploaded": manifest_ok,
    }


# ── Audit log ─────────────────────────────────────────────────────────────

def write_audit_log(
    scoring_run_id: str,
    artefact: dict,
    scored: pd.DataFrame,
    local_path: Path,
    s3_result: dict,
) -> Path:
    """Write a structured JSON audit log entry for every scoring run."""
    bucket_counts = scored["risk_bucket"].value_counts().to_dict()
    entry = {
        "scoring_run_id":     scoring_run_id,
        "model_run_id":       artefact.get("run_id"),
        "model_trained_at":   artefact.get("trained_at"),
        "scored_at":          datetime.utcnow().isoformat(),
        "records_scored":     len(scored),
        "fraud_flags":        int(scored["fraud_flag"].sum()),
        "fraud_flag_rate":    round(scored["fraud_flag"].mean(), 6),
        "risk_bucket_counts": bucket_counts,
        "decision_threshold": artefact.get("threshold"),
        "local_output_path":  str(local_path),
        "s3_csv_key":         s3_result.get("s3_csv_key"),
        "s3_manifest_key":    s3_result.get("s3_manifest_key"),
        "model_metrics":      artefact.get("metrics", {}),
    }

    log_path = LOG_DIR / f"audit_{scoring_run_id}.json"
    with open(log_path, "w") as f:
        json.dump(entry, f, indent=2)
    logger.info("Audit log written → %s", log_path)
    return log_path


# ── Full scoring run ──────────────────────────────────────────────────────

def run_scoring(df: pd.DataFrame, artefact: dict) -> dict:
    """
    End-to-end scoring run:  score → save → upload → audit.
    Returns a summary dict suitable for orchestration.
    """
    scoring_run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S_") + str(uuid.uuid4())[:8]

    scored     = score_batch(df, artefact, scoring_run_id)
    local_path = save_scored_output(scored, scoring_run_id)

    manifest = {
        "scoring_run_id": scoring_run_id,
        "model_run_id":   artefact.get("run_id"),
        "records":        len(scored),
        "fraud_flags":    int(scored["fraud_flag"].sum()),
        "threshold":      artefact.get("threshold"),
        "schema":         list(scored.columns),
    }
    s3_result  = upload_scored_outputs(local_path, scoring_run_id, manifest)
    audit_path = write_audit_log(scoring_run_id, artefact, scored, local_path, s3_result)

    return {
        "scoring_run_id": scoring_run_id,
        "records_scored": len(scored),
        "fraud_flags":    int(scored["fraud_flag"].sum()),
        "local_output":   str(local_path),
        "audit_log":      str(audit_path),
        "s3_result":      s3_result,
        "scored_df":      scored,
    }
