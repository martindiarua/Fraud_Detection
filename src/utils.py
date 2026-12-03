import json

import joblib
import numpy as np


def save_model(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(path)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(data), indent=2))


def load_json(path):
    return json.loads(path.read_text())


def print_metrics(model_name, metrics):
    tuned = metrics["at_threshold"]
    naive = metrics["at_0.5"]
    print("=" * 40)
    print(model_name)
    print("=" * 40)
    print(f"Test frauds      : {metrics['n_fraud']} of {metrics['n_samples']:,}")
    print(f"Average precision: {metrics['average_precision']:.3f}")
    print(f"ROC AUC          : {metrics['roc_auc']:.3f}")
    print(
        f"@ tuned threshold {tuned['threshold']:.3f}: "
        f"precision {tuned['precision']:.3f}, recall {tuned['recall']:.3f}, F1 {tuned['f1']:.3f}"
    )
    print(
        f"@ 0.5 threshold      : "
        f"precision {naive['precision']:.3f}, recall {naive['recall']:.3f}, F1 {naive['f1']:.3f}"
    )
    for recall, precision in metrics["precision_at_recall"].items():
        print(f"Precision at recall >= {recall}: {precision:.3f}")
    print()
