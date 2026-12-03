import pytest

import src.config as cfg
from src.synthetic import make_synthetic_paysim
from src.workflow import run_training


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic_paysim(n=12_000, fraud_rate=0.03, seed=1)


@pytest.fixture(scope="session")
def trained_dirs(tmp_path_factory):
    """One quick training run on synthetic data, shared by the slower tests."""
    root = tmp_path_factory.mktemp("run")
    model_dir, report_dir = root / "models", root / "reports"
    result = run_training(
        model_names=["Logistic Regression", "Random Forest", "LightGBM"],
        synthetic=12_000,
        quick=True,
        model_dir=model_dir,
        report_dir=report_dir,
        verbose=False,
    )
    return {"model_dir": model_dir, "report_dir": report_dir, "result": result}


@pytest.fixture
def use_trained_models(trained_dirs, monkeypatch):
    monkeypatch.setattr(cfg, "MODEL_DIR", trained_dirs["model_dir"])
    return trained_dirs
