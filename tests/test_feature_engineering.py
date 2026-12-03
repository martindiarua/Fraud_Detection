import pandas as pd
import pytest

import src.config as cfg
from src.feature_engineering import FeatureEngineer


def _frame():
    return pd.DataFrame(
        {
            "step": [1, 25, 50],
            "type": ["TRANSFER", "CASH_OUT", "PAYMENT"],
            "amount": [1000.0, 250_000.0, 50.0],
            "oldbalanceOrg": [1000.0, 300_000.0, 0.0],
            "oldbalanceDest": [0.0, 10.0, 5.0],
        }
    )


def test_adds_all_engineered_columns():
    out = FeatureEngineer().fit_transform(_frame())
    for col in cfg.ENGINEERED_COLS:
        assert col in out.columns


def test_values():
    out = FeatureEngineer().transform(_frame())
    assert out["Hour"].tolist() == [1, 1, 2]
    assert out["Day"].tolist() == [0, 1, 2]
    assert out["IsLargeTransaction"].tolist() == [0, 1, 0]
    assert out["DestinationEmpty"].tolist() == [1, 0, 0]
    assert out["BalanceDiffOrig"].tolist() == [0.0, 50_000.0, -50.0]
    # Row 0 empties the account exactly; row 1 does not; row 2 has no balance to drain.
    assert out["DrainsOrigAccount"].tolist() == [1, 0, 0]


def test_does_not_mutate_input():
    frame = _frame()
    before = frame.copy()
    FeatureEngineer().transform(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_missing_column_raises():
    with pytest.raises(ValueError, match="Missing required columns"):
        FeatureEngineer().transform(_frame().drop(columns=["amount"]))
