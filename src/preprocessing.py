"""Cleaning helpers and the column transformer."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import src.config as cfg


def pre_process(data):
    """Drop columns the model must not use (identifiers and post-transaction balances)."""
    return data.drop(columns=cfg.IRRELEVANT_COLUMNS, errors="ignore")


def split_data(data):
    """Separate features and target."""
    X = data.drop(columns=[cfg.TARGET])
    y = data[cfg.TARGET]
    return X, y


def build_preprocessor(scale_numeric=True):
    """Column transformer covering ALL engineered features.

    ``remainder`` is "drop" by default in scikit-learn, so every column the model should
    see has to be listed here explicitly (this was the bug in the first version, where the
    engineered columns were created and then silently discarded).
    """
    return ColumnTransformer(
        [
            ("num", StandardScaler() if scale_numeric else "passthrough", cfg.NUM_COLS),
            ("bin", "passthrough", cfg.BIN_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cfg.CAT_COLS),
        ],
        remainder="drop",
    )
