"""
main.py — End-to-end pipeline orchestrator.

Usage:
  python main.py              # train + score + evaluate + generate docs
  python main.py --score-only --model models/fraud_model_<run_id>.pkl
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Configure logging before any local imports
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("main")

from config import MODEL_DIR, OUTPUT_DIR, PLOT_DIR
from data_ingestion import load_data
from evaluate import generate_all_plots
from score import run_scoring
from train import load_artefacts, train


def run_full_pipeline(args):
    # ── 1. Train ──────────────────────────────────────────────────────────
    logger.info("━━━ PHASE 1 / TRAINING ━━━")
    result = train(use_synthetic=True)

    model        = result["model"]
    imp          = result["imp"]
    scaler       = result["scaler"]
    feature_cols = result["feature_cols"]
    threshold    = result["threshold"]
    artefact     = load_artefacts(result["artefact_path"])

    logger.info("Training complete. Run ID: %s", result["run_id"])
    logger.info("Test AUC-ROC : %.4f", result["metrics"]["test"]["auc_roc"])
    logger.info("Test AUC-PR  : %.4f", result["metrics"]["test"]["auc_pr"])
    logger.info("Fraud F1     : %.4f", result["metrics"]["test"]["fraud_f1"])
    logger.info("Fraud Recall : %.4f", result["metrics"]["test"]["fraud_recall"])
    logger.info("Threshold    : %.4f", threshold)

    # ── 2. Evaluate & Plot ────────────────────────────────────────────────
    logger.info("━━━ PHASE 2 / EVALUATION ━━━")
    X_test = result["X_test"]
    y_test = result["y_test"]
    plot_paths = generate_all_plots(model, X_test, y_test, feature_cols, threshold)
    logger.info("Generated %d plots in %s", len(plot_paths), PLOT_DIR)

    # ── 3. Batch Scoring ──────────────────────────────────────────────────
    logger.info("━━━ PHASE 3 / SCORING ━━━")
    # Score a fresh batch (simulate production ingest)
    new_batch = load_data(use_synthetic=True)
    new_batch = new_batch.drop(columns=["is_fraud"], errors="ignore")
    scoring_result = run_scoring(new_batch, artefact)

    logger.info("Scoring complete.")
    logger.info("Records scored : %d", scoring_result["records_scored"])
    logger.info("Fraud flags    : %d", scoring_result["fraud_flags"])
    logger.info("Output CSV     : %s", scoring_result["local_output"])
    logger.info("Audit log      : %s", scoring_result["audit_log"])

    # ── 4. Summary ────────────────────────────────────────────────────────
    summary = {
        "training": result["metrics"],
        "scoring":  {
            k: v for k, v in scoring_result.items() if k != "scored_df"
        },
        "plots": [str(p) for p in plot_paths],
    }
    summary_path = OUTPUT_DIR / f"pipeline_summary_{result['run_id']}.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Pipeline summary → %s", summary_path)
    return summary


def run_score_only(args):
    if not args.model:
        logger.error("--model <path> required for --score-only mode.")
        sys.exit(1)
    artefact = load_artefacts(args.model)
    batch    = load_data(use_synthetic=True)
    batch    = batch.drop(columns=["is_fraud"], errors="ignore")
    result   = run_scoring(batch, artefact)
    logger.info("Score-only run complete: %s", result["scoring_run_id"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Identity Fraud Detection Pipeline")
    parser.add_argument("--score-only", action="store_true",
                        help="Skip training; score with an existing model")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to serialised model .pkl (required with --score-only)")
    args = parser.parse_args()

    if args.score_only:
        run_score_only(args)
    else:
        run_full_pipeline(args)
