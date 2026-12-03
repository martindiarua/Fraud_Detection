"""Assembles the full modelling pipeline."""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

import src.config as cfg
from src.feature_engineering import FeatureEngineer


def build_pipeline(config, imbalance=None):
    """feature engineering -> preprocessing -> [SMOTE] -> model.

    SMOTE is part of the pipeline, so during cross-validation it is applied to the
    training folds only (no leakage into the validation folds).
    """
    imbalance = imbalance or cfg.IMBALANCE_STRATEGY
    steps = [
        ("feature_engineering", FeatureEngineer()),
        ("preprocessor", config["preprocessor"]),
    ]
    if imbalance == "smote":
        steps.append(
            (
                "smote",
                SMOTE(
                    sampling_strategy=cfg.SMOTE_SAMPLING_STRATEGY,
                    random_state=cfg.RANDOM_STATE,
                ),
            )
        )
    steps.append(("model", config["model"]))
    return Pipeline(steps)
