"""Metrics and threshold selection for rare-event classification."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

import src.config as cfg


def select_threshold(y_true, y_prob, strategy=None, min_recall=None):
    """Pick a decision threshold from labelled scores.

    strategy="f1"      threshold that maximises F1
    strategy="recall"  highest threshold that still reaches ``min_recall``
                       (i.e. the best precision at that recall)
    """
    strategy = strategy or cfg.THRESHOLD_STRATEGY
    min_recall = cfg.MIN_RECALL if min_recall is None else min_recall

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    precision, recall = precision[:-1], recall[:-1]  # align with `thresholds`
    if len(thresholds) == 0:
        return 0.5

    if strategy == "f1":
        denom = precision + recall
        f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
        return float(thresholds[int(np.argmax(f1))])

    if strategy == "recall":
        ok = np.flatnonzero(recall >= min_recall)
        if len(ok) == 0:
            return float(thresholds[0])
        return float(thresholds[ok[-1]])

    raise ValueError(f"Unknown threshold strategy: {strategy!r} (use 'f1' or 'recall')")


def precision_at_recall(y_true, y_prob, min_recall):
    """Best precision achievable while keeping recall >= ``min_recall``."""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ok = recall >= min_recall
    return float(precision[ok].max()) if ok.any() else 0.0


def _threshold_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "report": classification_report(y_true, y_pred, zero_division=0),
    }


def calculate_metrics(y_true, y_prob, threshold):
    """Threshold-free and thresholded metrics for one model.

    Includes the metrics at the tuned threshold and at the naive 0.5 cutoff so the effect
    of tuning is visible.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    return {
        "n_samples": int(len(y_true)),
        "n_fraud": int(y_true.sum()),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "at_threshold": _threshold_metrics(y_true, y_prob, threshold),
        "at_0.5": _threshold_metrics(y_true, y_prob, 0.5),
        "precision_at_recall": {
            f"{r:.2f}": precision_at_recall(y_true, y_prob, r) for r in cfg.RECALL_TARGETS
        },
    }


def evaluate_models(probs, y_true, thresholds):
    """``probs``/``thresholds`` are dicts keyed by model name."""
    return {name: calculate_metrics(y_true, prob, thresholds[name]) for name, prob in probs.items()}
