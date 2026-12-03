"""Loading the raw PaySim CSV."""

from pathlib import Path

import pandas as pd

import src.config as cfg


def load_data(path=None, sample=None):
    """Read the PaySim CSV, keeping only the columns the project needs.

    ``sample`` takes a plain random sample of rows (handy for quick experiments, but it
    leaves very few frauds, so do not use it for final numbers).
    """
    path = Path(path) if path is not None else cfg.DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download the PaySim dataset ('Synthetic Financial Datasets For Fraud Detection' "
            "on Kaggle) and save it as data/raw/paysim_fraud_detection_dataset.csv, "
            "or run with --synthetic to try the pipeline on generated data."
        )

    df = pd.read_csv(path, usecols=cfg.LOAD_COLUMNS)
    if sample is not None and sample < len(df):
        df = df.sample(n=sample, random_state=cfg.RANDOM_STATE).reset_index(drop=True)
    return df
