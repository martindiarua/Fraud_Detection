"""Synthetic PaySim-like data for tests and smoke runs.

This is NOT real data. It mimics the schema and the main fraud pattern (fraud only in
TRANSFER / CASH_OUT, usually draining the origin account) so the pipeline can be exercised
without downloading the 470 MB PaySim file. Never report metrics computed on it.
"""

import numpy as np
import pandas as pd

TYPES = ["PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER", "DEBIT"]
TYPE_PROBS = [0.34, 0.22, 0.35, 0.08, 0.01]


def make_synthetic_paysim(n=20_000, fraud_rate=0.02, seed=0):
    rng = np.random.default_rng(seed)

    tx_type = rng.choice(TYPES, size=n, p=TYPE_PROBS)
    step = rng.integers(1, 744, size=n)
    amount = np.exp(rng.normal(11.0, 1.3, size=n)).round(2)
    old_org = np.where(rng.random(n) < 0.3, 0.0, np.exp(rng.normal(10.5, 2.0, size=n))).round(2)
    old_dest = np.where(rng.random(n) < 0.4, 0.0, np.exp(rng.normal(12.0, 1.5, size=n))).round(2)
    is_fraud = np.zeros(n, dtype=int)

    risky = np.flatnonzero(np.isin(tx_type, ["TRANSFER", "CASH_OUT"]))

    # Hard negatives: some legitimate risky transactions also drain the account.
    drain_legit = rng.choice(risky, size=max(1, int(0.03 * len(risky))), replace=False)
    old_org[drain_legit] = amount[drain_legit]

    n_fraud = max(2, int(n * fraud_rate))
    fraud_idx = rng.choice(risky, size=min(n_fraud, len(risky)), replace=False)
    is_fraud[fraud_idx] = 1
    old_org[fraud_idx] = np.exp(rng.normal(12.5, 1.5, size=len(fraud_idx))).round(2)
    drains = rng.random(len(fraud_idx)) < 0.85
    amount[fraud_idx] = np.where(
        drains, old_org[fraud_idx], (old_org[fraud_idx] * rng.uniform(0.3, 0.9, len(fraud_idx)))
    ).round(2)
    old_dest[fraud_idx] = np.where(rng.random(len(fraud_idx)) < 0.5, 0.0, old_dest[fraud_idx])

    outgoing = tx_type != "CASH_IN"
    new_org = np.where(outgoing, np.maximum(old_org - amount, 0), old_org + amount)
    new_dest = old_dest + amount

    return pd.DataFrame(
        {
            "step": step,
            "type": tx_type,
            "amount": amount,
            "nameOrig": [f"C{i}" for i in rng.integers(10**8, 10**9, size=n)],
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org.round(2),
            "nameDest": [f"C{i}" for i in rng.integers(10**8, 10**9, size=n)],
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest.round(2),
            "isFraud": is_fraud,
            "isFlaggedFraud": 0,
        }
    )
