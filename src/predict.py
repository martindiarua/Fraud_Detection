"""Scoring new transactions with a saved model."""

import pandas as pd

import src.config as cfg
from src.utils import load_json, load_model

REQUIRED_COLUMNS = cfg.RAW_FEATURES


def load_artifacts(model_name=None, model_dir=None):
    """Load ``(pipeline, threshold, model_name)``; defaults to the best model of the last run."""
    threshold_file = cfg.threshold_path(model_dir)
    if not threshold_file.exists():
        raise FileNotFoundError(
            f"No trained models found ({threshold_file} is missing). "
            "Run `python main.py train` first."
        )
    info = load_json(threshold_file)
    model_name = model_name or info["best_model"]
    if model_name not in info["models"]:
        raise ValueError(f"Unknown model {model_name!r}. Trained models: {list(info['models'])}")

    path = cfg.model_path(model_name, model_dir)
    if not path.exists():
        raise FileNotFoundError(f"Model file missing: {path}")
    return load_model(path), float(info["models"][model_name]["threshold"]), model_name


def predict(data, model_name=None, threshold=None, model_dir=None):
    """Score a DataFrame of transactions.

    Returns a DataFrame (same index) with ``fraud_probability`` and ``is_fraud``.
    ``threshold`` overrides the one tuned during training.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    pipeline, tuned_threshold, _ = load_artifacts(model_name, model_dir)
    threshold = tuned_threshold if threshold is None else threshold

    probability = pipeline.predict_proba(data[REQUIRED_COLUMNS])[:, 1]
    return pd.DataFrame(
        {
            "fraud_probability": probability,
            "is_fraud": (probability >= threshold).astype(int),
        },
        index=data.index,
    )
