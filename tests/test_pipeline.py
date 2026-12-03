import pytest

import src.config as cfg
from src.modeling import get_models
from src.pipeline import build_pipeline
from src.preprocessing import pre_process, split_data


@pytest.fixture(scope="module")
def Xy(synthetic_df):
    return split_data(pre_process(synthetic_df))


@pytest.mark.parametrize("imbalance", ["class_weight", "smote", "none"])
def test_engineered_features_reach_the_model(Xy, imbalance):
    """Regression test: the first version created engineered features and then dropped them."""
    X, y = Xy
    for name, config in get_models(imbalance, ["Random Forest"]).items():
        pipe = build_pipeline(config, imbalance).fit(X.iloc[:3000], y.iloc[:3000])
        features = set(pipe.named_steps["preprocessor"].get_feature_names_out())
        for col in cfg.ENGINEERED_COLS:
            assert any(col in f for f in features), f"{col} missing for {name}/{imbalance}"


@pytest.mark.parametrize("name", cfg.MODEL_NAMES)
def test_each_model_fits_and_predicts(Xy, name):
    X, y = Xy
    config = get_models("class_weight", [name])[name]
    pipe = build_pipeline(config, "class_weight").fit(X.iloc[:3000], y.iloc[:3000])
    proba = pipe.predict_proba(X.iloc[3000:3100])
    assert proba.shape == (100, 2)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_only_one_imbalance_strategy_is_active():
    smote_models = get_models("smote")
    assert all(m["model"].get_params().get("class_weight") is None for m in smote_models.values())
    assert "smote" in build_pipeline(smote_models["Random Forest"], "smote").named_steps
    assert (
        "smote"
        not in build_pipeline(
            get_models("class_weight")["Random Forest"], "class_weight"
        ).named_steps
    )


def test_unknown_options_raise():
    with pytest.raises(ValueError):
        get_models("oversample")
    with pytest.raises(ValueError):
        get_models("none", ["Not A Model"])
