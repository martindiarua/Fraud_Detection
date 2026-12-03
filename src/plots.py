"""Evaluation figures (drawn with the object-oriented API, so no GUI backend is needed)."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve, roc_curve


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path


def plot_pr_curves(y_true, probs, path):
    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    for name, prob in probs.items():
        precision, recall, _ = precision_recall_curve(y_true, prob)
        ax.plot(recall, precision, label=name)
    ax.axhline(float(np.mean(y_true)), color="grey", linestyle="--", label="Chance (prevalence)")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test set)")
    ax.legend()
    return _save(fig, path)


def plot_roc_curves(y_true, probs, path):
    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    for name, prob in probs.items():
        fpr, tpr, _ = roc_curve(y_true, prob)
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    ax.legend()
    return _save(fig, path)


def plot_confusion_matrix(metrics, name, path):
    m = metrics["at_threshold"]
    matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig = Figure(figsize=(4.5, 4))
    ax = fig.subplots()
    ax.imshow(matrix, cmap="Blues")
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Legit", "Fraud"],
        yticklabels=["Legit", "Fraud"],
        xlabel="Predicted",
        ylabel="Actual",
        title=f"{name} @ threshold {m['threshold']:.3f}",
    )
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center")
    return _save(fig, path)


def feature_importances(pipeline):
    """Return ``(names, values)`` for the fitted model, or ``None`` if unavailable."""
    model = pipeline.named_steps["model"]
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_).ravel()
    else:
        return None
    return list(names), values


def plot_feature_importance(pipeline, name, path, top=15):
    result = feature_importances(pipeline)
    if result is None:
        return None
    names, values = result
    order = np.argsort(values)[::-1][:top][::-1]
    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    ax.barh([names[i] for i in order], values[order])
    ax.set(title=f"Feature importance: {name}")
    return _save(fig, path)
