"""
train.py — XGBoost fraud detection model training.

Pipeline:
  1. Load & split data (stratified train/val/test)
  2. Feature engineering (fit on train only)
  3. SMOTE over-sampling on training set
  4. XGBoost training with early stopping on validation AUC-PR
  5. Decision-threshold tuning (maximise F1 on fraud class)
  6. Full evaluation (AUC-ROC, AUC-PR, classification report)
  7. Serialise model artefacts
"""

import json
import logging
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    average_precision_score, classification_report,
    precision_recall_curve, roc_auc_score
)
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from xgboost import XGBClassifier

from config import (
    DEFAULT_DECISION_THRESHOLD, MODEL_DIR, RANDOM_SEED,
    SMOTE_SAMPLING_STRATEGY, TARGET_COLUMN, TEST_SIZE,
    THRESHOLD_SEARCH_STEP, VALIDATION_SIZE, XGB_PARAMS
)
from data_ingestion import load_data
from feature_engineering import fit_transform, transform_only

logger = logging.getLogger(__name__)


# ── Splitting ─────────────────────────────────────────────────────────────

def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified split into train / val / test."""
    train_val, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET_COLUMN],
        random_state=RANDOM_SEED
    )
    # val fraction relative to original dataset
    val_relative = VALIDATION_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_relative, stratify=train_val[TARGET_COLUMN],
        random_state=RANDOM_SEED
    )
    logger.info(
        "Split — train: %d | val: %d | test: %d  (fraud rates: %.2f%% / %.2f%% / %.2f%%)",
        len(train), len(val), len(test),
        train[TARGET_COLUMN].mean() * 100,
        val[TARGET_COLUMN].mean() * 100,
        test[TARGET_COLUMN].mean() * 100,
    )
    return train, val, test


# ── SMOTE ─────────────────────────────────────────────────────────────────

def apply_smote(
    X: pd.DataFrame, y: pd.Series
) -> Tuple[pd.DataFrame, pd.Series]:
    """Over-sample the minority (fraud) class on the training split only."""
    sm = SMOTE(
        sampling_strategy=SMOTE_SAMPLING_STRATEGY,
        random_state=RANDOM_SEED,
        k_neighbors=5,
    )
    X_res, y_res = sm.fit_resample(X, y)
    logger.info(
        "SMOTE: %d → %d samples | fraud: %.1f%%",
        len(y), len(y_res), y_res.mean() * 100
    )
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=TARGET_COLUMN)


# ── Threshold tuning ──────────────────────────────────────────────────────

def tune_threshold(
    model: XGBClassifier,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    feature_cols: list[str],
) -> float:
    """
    Search over decision thresholds and pick the one that maximises F1
    for the fraud (positive) class on the validation set.
    """
    probs = model.predict_proba(X_val[feature_cols])[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_val, probs)

    best_thresh = DEFAULT_DECISION_THRESHOLD
    best_f1 = 0.0
    for p, r, t in zip(precision[:-1], recall[:-1], thresholds):
        if (p + r) > 0:
            f1 = 2 * p * r / (p + r)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = t

    logger.info("Threshold tuning → best_thresh=%.3f  best_f1=%.4f", best_thresh, best_f1)
    return float(best_thresh)


# ── Evaluation ────────────────────────────────────────────────────────────

def evaluate(
    model: XGBClassifier,
    X: pd.DataFrame,
    y: pd.Series,
    feature_cols: list[str],
    threshold: float,
    split_name: str = "test",
) -> Dict:
    probs = model.predict_proba(X[feature_cols])[:, 1]
    preds = (probs >= threshold).astype(int)

    auc_roc = roc_auc_score(y, probs)
    auc_pr  = average_precision_score(y, probs)
    report  = classification_report(y, preds, target_names=["legit", "fraud"],
                                    output_dict=True)

    logger.info(
        "[%s] AUC-ROC=%.4f | AUC-PR=%.4f | Fraud F1=%.4f | "
        "Precision=%.4f | Recall=%.4f",
        split_name, auc_roc, auc_pr,
        report["fraud"]["f1-score"],
        report["fraud"]["precision"],
        report["fraud"]["recall"],
    )

    metrics = {
        "split":          split_name,
        "threshold":      threshold,
        "auc_roc":        round(auc_roc, 4),
        "auc_pr":         round(auc_pr, 4),
        "fraud_precision":round(report["fraud"]["precision"], 4),
        "fraud_recall":   round(report["fraud"]["recall"], 4),
        "fraud_f1":       round(report["fraud"]["f1-score"], 4),
        "support_fraud":  int(report["fraud"]["support"]),
        "support_legit":  int(report["legit"]["support"]),
    }
    return metrics


# ── Serialise artefacts ───────────────────────────────────────────────────

def save_artefacts(
    model, imp, scaler, feature_cols, threshold, metrics, run_id
):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artefact = {
        "model":        model,
        "imputer":      imp,
        "scaler":       scaler,
        "feature_cols": feature_cols,
        "threshold":    threshold,
        "run_id":       run_id,
        "trained_at":   datetime.utcnow().isoformat(),
        "metrics":      metrics,
    }
    path = MODEL_DIR / f"fraud_model_{run_id}.pkl"
    with open(path, "wb") as f:
        pickle.dump(artefact, f)
    logger.info("Artefacts saved → %s", path)

    # Human-readable metrics
    metrics_path = MODEL_DIR / f"metrics_{run_id}.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    return path


def load_artefacts(path: str | Path) -> Dict:
    with open(path, "rb") as f:
        return pickle.load(f)


# ── Main training function ────────────────────────────────────────────────

def train(use_synthetic: bool = True) -> Dict:
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    logger.info("=== Training run %s ===", run_id)

    # 1. Load data
    df = load_data(use_synthetic=use_synthetic)

    # 2. Split
    train_df, val_df, test_df = split_data(df)

    # 3. Feature engineering (fit on train only)
    train_eng, imp, scaler, feature_cols = fit_transform(train_df)
    val_eng  = transform_only(val_df,  imp, scaler, feature_cols)
    test_eng = transform_only(test_df, imp, scaler, feature_cols)

    X_train = train_eng[feature_cols]
    y_train = train_eng[TARGET_COLUMN]
    X_val   = val_eng[feature_cols]
    y_val   = val_eng[TARGET_COLUMN]
    X_test  = test_eng[feature_cols]
    y_test  = test_eng[TARGET_COLUMN]

    # 4. SMOTE
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    # 5. Train XGBoost
    params = {k: v for k, v in XGB_PARAMS.items() if k != "use_label_encoder"}
    model = XGBClassifier(**params)
    model.fit(
        X_train_res, y_train_res,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    best_iter = getattr(model, "best_iteration", params.get("n_estimators", "N/A"))
    logger.info("XGBoost training complete. Best/final iteration: %s", best_iter)

    # 6. Threshold tuning
    threshold = tune_threshold(model, X_val, y_val, feature_cols)

    # 7. Evaluate
    val_metrics  = evaluate(model, X_val,  y_val,  feature_cols, threshold, "val")
    test_metrics = evaluate(model, X_test, y_test, feature_cols, threshold, "test")

    all_metrics = {
        "run_id":       run_id,
        "validation":   val_metrics,
        "test":         test_metrics,
        "n_features":   len(feature_cols),
        "n_train":      len(X_train_res),
        "n_test":       len(X_test),
        "smote_ratio":  SMOTE_SAMPLING_STRATEGY,
    }

    # 8. Save
    artefact_path = save_artefacts(
        model, imp, scaler, feature_cols, threshold, all_metrics, run_id
    )

    return {
        "run_id":         run_id,
        "artefact_path":  str(artefact_path),
        "metrics":        all_metrics,
        "model":          model,
        "imp":            imp,
        "scaler":         scaler,
        "feature_cols":   feature_cols,
        "threshold":      threshold,
        "test_df":        test_df,
        "test_eng":       test_eng,
        "X_test":         X_test,
        "y_test":         y_test,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = train()
    print(json.dumps(result["metrics"], indent=2))
