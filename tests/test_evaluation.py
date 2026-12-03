import numpy as np
import pytest

from src.evaluation import calculate_metrics, precision_at_recall, select_threshold


@pytest.fixture
def scores():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(950), np.ones(50)].astype(int)
    p = np.r_[rng.beta(1, 8, 950), rng.beta(5, 2, 50)]
    return y, p


def test_f1_threshold_beats_default_on_imbalanced_scores(scores):
    y, p = scores
    t = select_threshold(y, p, "f1")
    tuned = calculate_metrics(y, p, t)["at_threshold"]["f1"]
    naive = calculate_metrics(y, p, 0.5)["at_threshold"]["f1"]
    assert tuned >= naive


def test_recall_strategy_meets_the_recall_target(scores):
    y, p = scores
    t = select_threshold(y, p, "recall", min_recall=0.9)
    pred = p >= t
    assert (pred & (y == 1)).sum() / y.sum() >= 0.9


def test_perfect_separation():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    m = calculate_metrics(y, p, select_threshold(y, p, "f1"))
    assert m["average_precision"] == 1.0
    assert m["at_threshold"]["precision"] == 1.0 and m["at_threshold"]["recall"] == 1.0
    assert precision_at_recall(y, p, 0.95) == 1.0


def test_confusion_counts_add_up(scores):
    y, p = scores
    m = calculate_metrics(y, p, 0.5)["at_threshold"]
    assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == len(y)
    assert m["tp"] + m["fn"] == int(y.sum())


def test_unknown_strategy_raises(scores):
    y, p = scores
    with pytest.raises(ValueError):
        select_threshold(y, p, "accuracy")
