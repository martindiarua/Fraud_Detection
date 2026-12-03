"""Hyperparameter search for each model."""

import time

from sklearn.base import clone
from sklearn.model_selection import (
    ParameterGrid,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    train_test_split,
)

import src.config as cfg
from src.modeling import get_models
from src.pipeline import build_pipeline


def _tuning_subsample(X, y, max_rows):
    """Stratified subsample used only to compare hyperparameters (all rows if small enough)."""
    if max_rows is None or len(X) <= max_rows:
        return X, y
    X_sub, _, y_sub, _ = train_test_split(
        X, y, train_size=max_rows, stratify=y, random_state=cfg.RANDOM_STATE
    )
    return X_sub, y_sub


def train_models(
    X_train,
    y_train,
    imbalance=None,
    model_names=None,
    n_splits=None,
    n_repeats=None,
    n_iter=None,
    n_jobs=None,
    tune_rows=None,
    log=None,
):
    """Search the hyperparameters of each model and return the fitted best pipelines.

    The search runs on a stratified subsample of at most ``tune_rows`` rows (hyperparameter
    rankings are stable well before 100k rows), then the winning settings are refitted on the
    full training set. Selection uses repeated stratified CV and average precision, which
    suits rare-event problems far better than F1 at a fixed 0.5 cutoff.

    ``log`` is an optional ``print``-like callable for progress messages.
    Returns ``{name: {"estimator", "best_params", "cv_score", "seconds"}}``.
    """
    imbalance = imbalance or cfg.IMBALANCE_STRATEGY
    n_splits = n_splits or cfg.N_SPLITS
    n_repeats = n_repeats or cfg.N_REPEATS
    n_iter = n_iter or cfg.N_ITER
    n_jobs = cfg.default_n_jobs() if n_jobs is None else n_jobs
    tune_rows = cfg.TUNE_MAX_ROWS if tune_rows is None else tune_rows
    log = log or (lambda message: None)

    cv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=cfg.RANDOM_STATE
    )
    X_tune, y_tune = _tuning_subsample(X_train, y_train, tune_rows)
    log(f"  tuning on {len(X_tune):,} rows, final fit on {len(X_train):,} rows, {n_jobs} worker(s)")

    results = {}
    models = get_models(imbalance, model_names)
    for position, (name, config) in enumerate(models.items(), start=1):
        started = time.time()
        pipeline = build_pipeline(config, imbalance)
        candidates = min(n_iter, len(ParameterGrid(config["params"])))
        log(
            f"[{position}/{len(models)}] {name}: searching {candidates} settings x "
            f"{cv.get_n_splits()} folds = {candidates * cv.get_n_splits()} fits..."
        )

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=config["params"],
            n_iter=candidates,
            cv=cv,
            scoring=cfg.SCORING,
            n_jobs=n_jobs,
            random_state=cfg.RANDOM_STATE,
            refit=False,
        )
        search.fit(X_tune, y_tune)
        log(f"    search done in {time.time() - started:.0f}s; refitting best on full training set")

        best = clone(pipeline).set_params(**search.best_params_)
        best.fit(X_train, y_train)

        seconds = time.time() - started
        log(
            f"    {name} finished in {seconds:.0f}s "
            f"(CV average precision {search.best_score_:.3f}, params {search.best_params_})"
        )
        results[name] = {
            "estimator": best,
            "best_params": search.best_params_,
            "cv_score": float(search.best_score_),
            "seconds": float(seconds),
        }
    return results
