"""Model definitions and their search spaces."""

import warnings

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import src.config as cfg
from src.preprocessing import build_preprocessor

try:  # LightGBM is optional so the rest of the project still works without it
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover
    LGBMClassifier = None


def _class_weight(imbalance):
    return "balanced" if imbalance == "class_weight" else None


def get_models(imbalance=None, names=None):
    """Return ``{name: {"model", "preprocessor", "params"}}``.

    Exactly one imbalance strategy is active: class weights, SMOTE (added in the
    pipeline), or nothing. They are not stacked, because SMOTE already balances the classes.
    """
    imbalance = imbalance or cfg.IMBALANCE_STRATEGY
    if imbalance not in ("class_weight", "smote", "none"):
        raise ValueError(f"Unknown imbalance strategy: {imbalance!r}")
    weight = _class_weight(imbalance)

    models = {
        "Logistic Regression": {
            "model": LogisticRegression(
                class_weight=weight, max_iter=1000, random_state=cfg.RANDOM_STATE
            ),
            "preprocessor": build_preprocessor(scale_numeric=True),
            "params": cfg.PARAM_SPACES["Logistic Regression"],
        },
        "Random Forest": {
            "model": RandomForestClassifier(
                class_weight=weight, n_jobs=1, random_state=cfg.RANDOM_STATE
            ),
            "preprocessor": build_preprocessor(scale_numeric=False),
            "params": cfg.PARAM_SPACES["Random Forest"],
        },
    }

    if LGBMClassifier is not None:
        models["LightGBM"] = {
            "model": LGBMClassifier(
                class_weight=weight,
                subsample_freq=1,
                n_jobs=1,
                verbosity=-1,
                random_state=cfg.RANDOM_STATE,
            ),
            "preprocessor": build_preprocessor(scale_numeric=False),
            "params": cfg.PARAM_SPACES["LightGBM"],
        }
    else:  # pragma: no cover
        warnings.warn("lightgbm is not installed; skipping the LightGBM model.", stacklevel=2)

    if names:
        unknown = [n for n in names if n not in models]
        if unknown:
            raise ValueError(f"Unknown or unavailable models: {unknown}. Available: {list(models)}")
        models = {n: models[n] for n in names}
    return models
