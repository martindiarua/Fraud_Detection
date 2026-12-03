"""Central configuration for the fraud detection project.

Everything tunable lives here so the rest of the code stays free of magic numbers.
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("FRAUD_MODEL_DIR", BASE_DIR / "models"))
REPORT_DIR = BASE_DIR / "reports" / "latest_run"

# Place the PaySim CSV here (see README for the download instructions).
DATA_PATH = BASE_DIR / "data" / "raw" / "paysim_fraud_detection_dataset.csv"

THRESHOLD_FILENAME = "thresholds.json"

# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
TARGET = "isFraud"

# Raw columns the model is allowed to use. Everything else in the CSV is ignored.
# `newbalanceOrig` / `newbalanceDest` are excluded on purpose: in PaySim they are
# updated *after* the transaction and leak the label.
RAW_FEATURES = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"]
LOAD_COLUMNS = RAW_FEATURES + [TARGET]

IRRELEVANT_COLUMNS = [
    "isFlaggedFraud",
    "newbalanceOrig",
    "newbalanceDest",
    "nameOrig",
    "nameDest",
]

# --------------------------------------------------------------------------- #
# Feature groups (after FeatureEngineer has run)
# --------------------------------------------------------------------------- #
LARGE_AMOUNT = 200_000

NUM_COLS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "Hour",
    "Day",
    "LogAmount",
    "BalanceDiffOrig",
    "BalanceToAmount",
]
BIN_COLS = ["IsLargeTransaction", "DestinationEmpty", "DrainsOrigAccount"]
CAT_COLS = ["type"]

ENGINEERED_COLS = [
    "Hour",
    "Day",
    "LogAmount",
    "IsLargeTransaction",
    "BalanceDiffOrig",
    "BalanceToAmount",
    "DestinationEmpty",
    "DrainsOrigAccount",
]

# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.2  # held out at natural fraud prevalence, never resampled
VAL_SIZE = 0.15  # share of the non-test data used to pick the decision threshold
SPLIT_STRATEGY = "stratified"  # "stratified" (random) or "temporal" (train on earlier steps)

# Only the *training* split is down-sampled: all frauds are kept and the legitimate
# transactions are capped at this number. Validation and test keep the real prevalence,
# so precision / recall there are honest.
TRAIN_MAX_LEGIT = 150_000

# Optional random row sample of the CSV, for quick experiments (None = use everything).
SAMPLE = None

# --------------------------------------------------------------------------- #
# Imbalance handling: pick ONE ("class_weight", "smote" or "none")
# --------------------------------------------------------------------------- #
IMBALANCE_STRATEGY = "class_weight"
SMOTE_SAMPLING_STRATEGY = 0.2  # minority/majority ratio after SMOTE

# --------------------------------------------------------------------------- #
# Model selection
# --------------------------------------------------------------------------- #
SCORING = "average_precision"
N_SPLITS = 3
N_REPEATS = 1
N_ITER = 6

# Hyperparameters are compared on a stratified subsample of the training set (rankings are
# stable well before 100k rows); the winner is then refitted on the full training set.
TUNE_MAX_ROWS = 100_000

# Cap on parallel search workers. Every worker holds its own copy of the data and of the
# fitted trees, so "all cores" can exhaust RAM on a laptop and make training crawl.
MAX_JOBS = 4


def default_n_jobs():
    """Parallel workers for the search: all cores but one, at most ``MAX_JOBS``."""
    return max(1, min(MAX_JOBS, (os.cpu_count() or 2) - 1))


MODEL_NAMES = ["Logistic Regression", "Random Forest", "LightGBM"]
MODEL_SLUGS = {
    "Logistic Regression": "logistic_regression",
    "Random Forest": "random_forest",
    "LightGBM": "lightgbm",
}

PARAM_SPACES = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1, 10],
    },
    "Random Forest": {
        # Bounded depth and leaf size keep the trees small: unlimited depth with
        # min_samples_leaf=1 builds huge trees that are slow and memory hungry.
        "model__n_estimators": [150, 250],
        "model__max_depth": [12, 18],
        "model__min_samples_leaf": [3, 5, 10],
    },
    "LightGBM": {
        "model__n_estimators": [200, 400],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__num_leaves": [15, 31, 63],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
    },
}

# --------------------------------------------------------------------------- #
# Decision threshold (chosen on the validation set, not on the test set)
# --------------------------------------------------------------------------- #
THRESHOLD_STRATEGY = "f1"  # "f1" or "recall" (highest precision with recall >= MIN_RECALL)
MIN_RECALL = 0.90
RECALL_TARGETS = (0.80, 0.90, 0.95)


def model_path(name, model_dir=None):
    """Path of the saved pipeline for a model name."""
    directory = Path(model_dir) if model_dir is not None else MODEL_DIR
    return directory / f"fraud_detection_{MODEL_SLUGS[name]}.joblib"


def threshold_path(model_dir=None):
    directory = Path(model_dir) if model_dir is not None else MODEL_DIR
    return directory / THRESHOLD_FILENAME
