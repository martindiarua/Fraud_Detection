"""Train / validation / test splitting.

Layout:
    test        natural fraud prevalence, never resampled (honest final numbers)
    validation  natural fraud prevalence, used only to choose the decision threshold
    train       all frauds kept, legitimate transactions capped at ``max_legit``
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split as tts

import src.config as cfg


@dataclass
class Splits:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def downsample_legit(X, y, max_legit, random_state=cfg.RANDOM_STATE):
    """Keep every fraud and at most ``max_legit`` legitimate rows (shuffled)."""
    pos_idx = np.flatnonzero(y.to_numpy() == 1)
    neg_idx = np.flatnonzero(y.to_numpy() == 0)

    rng = np.random.default_rng(random_state)
    if max_legit is not None and len(neg_idx) > max_legit:
        neg_idx = rng.choice(neg_idx, size=max_legit, replace=False)

    keep = rng.permutation(np.concatenate([pos_idx, neg_idx]))
    return X.iloc[keep].reset_index(drop=True), y.iloc[keep].reset_index(drop=True)


def _temporal_split(X, y, fraction):
    """Last ``fraction`` of rows by ``step`` go to the second part."""
    order = np.argsort(X["step"].to_numpy(), kind="stable")
    cut = int(round(len(order) * (1 - fraction)))
    first, second = order[:cut], order[cut:]
    return (
        X.iloc[first].reset_index(drop=True),
        X.iloc[second].reset_index(drop=True),
        y.iloc[first].reset_index(drop=True),
        y.iloc[second].reset_index(drop=True),
    )


def _random_split(X, y, fraction, random_state):
    X_a, X_b, y_a, y_b = tts(X, y, test_size=fraction, random_state=random_state, stratify=y)
    return (
        X_a.reset_index(drop=True),
        X_b.reset_index(drop=True),
        y_a.reset_index(drop=True),
        y_b.reset_index(drop=True),
    )


def split_datasets(
    X,
    y,
    strategy=None,
    test_size=None,
    val_size=None,
    max_legit=cfg.TRAIN_MAX_LEGIT,
    random_state=cfg.RANDOM_STATE,
):
    """Return train / validation / test splits (see module docstring)."""
    strategy = strategy or cfg.SPLIT_STRATEGY
    test_size = cfg.TEST_SIZE if test_size is None else test_size
    val_size = cfg.VAL_SIZE if val_size is None else val_size

    if strategy == "stratified":
        X_dev, X_test, y_dev, y_test = _random_split(X, y, test_size, random_state)
        X_tr, X_val, y_tr, y_val = _random_split(X_dev, y_dev, val_size, random_state)
    elif strategy == "temporal":
        X_dev, X_test, y_dev, y_test = _temporal_split(X, y, test_size)
        X_tr, X_val, y_tr, y_val = _temporal_split(X_dev, y_dev, val_size)
    else:
        raise ValueError(f"Unknown split strategy: {strategy!r} (use 'stratified' or 'temporal')")

    for name, target in (("validation", y_val), ("test", y_test)):
        if int(target.sum()) == 0:
            raise ValueError(
                f"The {name} split contains no fraud cases; use more data or another split."
            )

    X_tr, y_tr = downsample_legit(X_tr, y_tr, max_legit, random_state)
    return Splits(X_tr, y_tr, X_val, y_val, X_test, y_test)
