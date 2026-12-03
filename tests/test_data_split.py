import numpy as np
import pytest

from src.data_split import downsample_legit, split_datasets
from src.preprocessing import pre_process, split_data


@pytest.fixture(scope="module")
def Xy(synthetic_df):
    X, y = split_data(pre_process(synthetic_df))
    X = X.copy()
    X["uid"] = np.arange(len(X))
    return X, y


def test_downsample_keeps_all_frauds_and_caps_legit(Xy):
    X, y = Xy
    X_s, y_s = downsample_legit(X, y, max_legit=500)
    assert int(y_s.sum()) == int(y.sum())
    assert int((y_s == 0).sum()) == 500
    assert X_s.index.tolist() == list(range(len(X_s)))


def test_stratified_split_is_disjoint_and_keeps_test_prevalence(Xy):
    X, y = Xy
    s = split_datasets(X, y, strategy="stratified", max_legit=2000)

    train, val, test = set(s.X_train.uid), set(s.X_val.uid), set(s.X_test.uid)
    assert not (train & val) and not (train & test) and not (val & test)
    assert abs(s.y_test.mean() - y.mean()) < 0.005
    assert abs(s.y_val.mean() - y.mean()) < 0.005
    # Training data has been rebalanced towards the minority class.
    assert s.y_train.mean() > y.mean()


def test_temporal_split_respects_time(Xy):
    X, y = Xy
    s = split_datasets(X, y, strategy="temporal", max_legit=None)
    assert s.X_train.step.max() <= s.X_val.step.min()
    assert s.X_val.step.max() <= s.X_test.step.min()
    assert len(s.X_train) + len(s.X_val) + len(s.X_test) == len(X)


def test_unknown_strategy_raises(Xy):
    X, y = Xy
    with pytest.raises(ValueError, match="Unknown split strategy"):
        split_datasets(X, y, strategy="random")
