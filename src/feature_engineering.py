"""Domain features for PaySim-style transactions."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

import src.config as cfg

REQUIRED_COLUMNS = ["step", "amount", "oldbalanceOrg", "oldbalanceDest"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds engineered columns and returns a DataFrame.

    Only information available *before* the transaction is used (old balances, amount,
    time), so nothing here leaks the label.
    """

    def __init__(self, large_amount=cfg.LARGE_AMOUNT):
        self.large_amount = large_amount

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        missing = [c for c in REQUIRED_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        X = X.copy()
        amount = X["amount"]
        old_org = X["oldbalanceOrg"]

        X["Hour"] = X["step"] % 24
        X["Day"] = X["step"] // 24
        X["LogAmount"] = np.log1p(amount)
        X["IsLargeTransaction"] = (amount > self.large_amount).astype(int)
        X["BalanceDiffOrig"] = old_org - amount
        X["BalanceToAmount"] = old_org / (amount + 1)
        X["DestinationEmpty"] = (X["oldbalanceDest"] == 0).astype(int)
        # Fraud in PaySim typically empties the origin account completely.
        X["DrainsOrigAccount"] = ((amount > 0) & ((old_org - amount).abs() <= 0.01)).astype(int)
        return X
