import pandas as pd
import pytest

import src.config as cfg
from src.predict import predict
from src.synthetic import make_synthetic_paysim
from src.utils import load_json
from src.workflow import run_prediction


def test_training_writes_all_artifacts(trained_dirs):
    model_dir, report_dir = trained_dirs["model_dir"], trained_dirs["report_dir"]
    for name in cfg.MODEL_NAMES:
        assert cfg.model_path(name, model_dir).exists()
    assert cfg.threshold_path(model_dir).exists()
    assert (report_dir / "metrics.json").exists()
    assert (report_dir / "pr_curves.png").exists()
    assert (report_dir / "roc_curves.png").exists()
    assert (report_dir / "feature_importance_random_forest.png").exists()


def test_metrics_file_is_marked_synthetic_and_valid(trained_dirs):
    data = load_json(trained_dirs["report_dir"] / "metrics.json")
    assert data["synthetic_data"] is True
    for m in data["metrics"].values():
        assert 0 <= m["average_precision"] <= 1
        assert 0 <= m["at_threshold"]["recall"] <= 1


def test_models_beat_chance_on_synthetic_data(trained_dirs):
    """The synthetic fraud pattern is learnable, so average precision must beat prevalence."""
    for name, m in trained_dirs["result"]["metrics"].items():
        prevalence = m["n_fraud"] / m["n_samples"]
        assert m["average_precision"] > 3 * prevalence, name


def test_best_model_is_selected_on_validation(trained_dirs):
    info = load_json(cfg.threshold_path(trained_dirs["model_dir"]))
    assert info["best_model"] in info["models"]
    best = max(info["models"], key=lambda n: info["models"][n]["val_average_precision"])
    assert info["best_model"] == best


def test_predict_returns_scores(trained_dirs):
    new = make_synthetic_paysim(n=200, fraud_rate=0.05, seed=7)
    out = predict(new, model_dir=trained_dirs["model_dir"])
    assert list(out.columns) == ["fraud_probability", "is_fraud"]
    assert len(out) == 200
    assert set(out["is_fraud"].unique()) <= {0, 1}


def test_predict_threshold_override(trained_dirs):
    new = make_synthetic_paysim(n=200, fraud_rate=0.05, seed=7)
    never = predict(new, threshold=1.01, model_dir=trained_dirs["model_dir"])
    always = predict(new, threshold=-0.01, model_dir=trained_dirs["model_dir"])
    assert never["is_fraud"].sum() == 0
    assert always["is_fraud"].sum() == 200


def test_predict_validates_columns(trained_dirs):
    bad = pd.DataFrame({"amount": [1.0]})
    with pytest.raises(ValueError, match="missing required columns"):
        predict(bad, model_dir=trained_dirs["model_dir"])


def test_predict_without_training_gives_helpful_error(tmp_path):
    new = make_synthetic_paysim(n=10, seed=3)
    with pytest.raises(FileNotFoundError, match="python main.py train"):
        predict(new, model_dir=tmp_path)


def test_csv_prediction_round_trip(trained_dirs, tmp_path):
    src = tmp_path / "in.csv"
    dst = tmp_path / "out.csv"
    make_synthetic_paysim(n=50, seed=5).to_csv(src, index=False)
    result = run_prediction(src, dst, model_dir=trained_dirs["model_dir"])
    assert dst.exists()
    assert {"fraud_probability", "is_fraud"} <= set(result.columns)
    assert len(pd.read_csv(dst)) == 50
