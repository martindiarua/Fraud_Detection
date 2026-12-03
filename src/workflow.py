"""High-level train / predict workflows used by the CLI and the tests."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

import src.config as cfg
from src import plots
from src.data_loader import load_data
from src.data_split import split_datasets
from src.evaluation import evaluate_models, select_threshold
from src.predict import predict
from src.preprocessing import pre_process, split_data
from src.synthetic import make_synthetic_paysim
from src.training import train_models
from src.utils import print_metrics, save_json, save_model


def run_training(
    model_names=None,
    imbalance=None,
    split=None,
    sample=None,
    synthetic=None,
    quick=False,
    data_path=None,
    model_dir=None,
    report_dir=None,
    verbose=True,
    n_jobs=None,
):
    """Load data, split, train, tune thresholds, evaluate, and save everything.

    ``synthetic=N`` uses N generated rows instead of the CSV. ``quick=True`` shrinks the
    hyperparameter search for smoke tests.
    """
    imbalance = imbalance or cfg.IMBALANCE_STRATEGY
    split = split or cfg.SPLIT_STRATEGY
    model_dir = Path(model_dir) if model_dir is not None else cfg.MODEL_DIR
    report_dir = Path(report_dir) if report_dir is not None else cfg.REPORT_DIR

    def log(message):
        if verbose:
            print(message, flush=True)

    log("Loading data...")
    if synthetic:
        raw = make_synthetic_paysim(n=synthetic, fraud_rate=0.02, seed=cfg.RANDOM_STATE)
    else:
        raw = load_data(data_path, sample=sample if sample is not None else cfg.SAMPLE)
    X, y = split_data(pre_process(raw))
    log(f"  {len(X):,} rows, {int(y.sum()):,} frauds ({y.mean():.3%})")

    log(f"Splitting ({split})...")
    splits = split_datasets(X, y, strategy=split)
    log(
        f"  train {len(splits.X_train):,} ({int(splits.y_train.sum()):,} frauds) | "
        f"val {len(splits.X_val):,} ({int(splits.y_val.sum()):,}) | "
        f"test {len(splits.X_test):,} ({int(splits.y_test.sum()):,})"
    )

    search_kwargs = {"n_splits": 2, "n_repeats": 1, "n_iter": 2} if quick else {}
    log(f"Training models (imbalance strategy: {imbalance})...")
    trained = train_models(
        splits.X_train,
        splits.y_train,
        imbalance=imbalance,
        model_names=model_names,
        n_jobs=n_jobs,
        log=log,
        **search_kwargs,
    )

    val_probs, test_probs, thresholds, threshold_info = {}, {}, {}, {}
    for name, result in trained.items():
        estimator = result["estimator"]
        val_probs[name] = estimator.predict_proba(splits.X_val)[:, 1]
        test_probs[name] = estimator.predict_proba(splits.X_test)[:, 1]
        thresholds[name] = select_threshold(splits.y_val, val_probs[name])
        threshold_info[name] = {
            "threshold": thresholds[name],
            "strategy": cfg.THRESHOLD_STRATEGY,
            "val_average_precision": float(average_precision_score(splits.y_val, val_probs[name])),
            "cv_score": result["cv_score"],
            "best_params": result["best_params"],
        }

    # The best model is chosen on the validation set, never on the test set.
    best_model = max(threshold_info, key=lambda n: threshold_info[n]["val_average_precision"])

    log("Evaluating on the untouched test set...")
    metrics = evaluate_models(test_probs, splits.y_test, thresholds)
    if verbose:
        for name, m in metrics.items():
            print_metrics(name, m)
    log(f"Best model by validation average precision: {best_model}")

    for name, result in trained.items():
        save_model(result["estimator"], cfg.model_path(name, model_dir))
    save_json(
        {
            "best_model": best_model,
            "imbalance_strategy": imbalance,
            "split_strategy": split,
            "models": threshold_info,
        },
        cfg.threshold_path(model_dir),
    )

    save_json(
        {
            "imbalance_strategy": imbalance,
            "split_strategy": split,
            "best_model": best_model,
            "synthetic_data": bool(synthetic),
            "metrics": metrics,
        },
        report_dir / "metrics.json",
    )
    plots.plot_pr_curves(splits.y_test, test_probs, report_dir / "pr_curves.png")
    plots.plot_roc_curves(splits.y_test, test_probs, report_dir / "roc_curves.png")
    for name, result in trained.items():
        slug = cfg.MODEL_SLUGS[name]
        plots.plot_confusion_matrix(metrics[name], name, report_dir / f"cm_{slug}.png")
        plots.plot_feature_importance(
            result["estimator"], name, report_dir / f"feature_importance_{slug}.png"
        )
    log(f"Saved models to {model_dir} and reports to {report_dir}")

    return {"metrics": metrics, "best_model": best_model, "thresholds": thresholds}


def run_prediction(input_path, output_path=None, model_name=None, threshold=None, model_dir=None):
    """Score a CSV of transactions and optionally write the result to a CSV."""
    data = pd.read_csv(input_path)
    scores = predict(data, model_name=model_name, threshold=threshold, model_dir=model_dir)
    result = pd.concat([data, scores], axis=1)
    if output_path:
        result.to_csv(output_path, index=False)
    return result
