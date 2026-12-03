"""Minimal FastAPI service for scoring transactions.

Run with:  uvicorn src.api:app --reload
Requires:  pip install -r requirements-api.txt   (and a trained model: python main.py train)
"""

from functools import lru_cache
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import REQUIRED_COLUMNS, load_artifacts

from fastapi.responses import RedirectResponse

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

app = FastAPI(title="Bank Transaction Fraud Detection", version="1.0.0")


class Transaction(BaseModel):
    step: int = Field(ge=0, description="Hour of the simulation (1-743 in PaySim)")
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(ge=0)
    oldbalanceOrg: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model: str


@lru_cache(maxsize=1)
def _artifacts():
    return load_artifacts()


@app.get("/health")
def health():
    try:
        _, threshold, name = _artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ok", "model": name, "threshold": threshold}


@app.post("/predict", response_model=list[Prediction])
def predict_transactions(transactions: list[Transaction]):
    if not transactions:
        raise HTTPException(status_code=422, detail="Send at least one transaction.")
    if len(transactions) > 1000:
        raise HTTPException(status_code=413, detail="At most 1000 transactions per request.")
    try:
        pipeline, threshold, name = _artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    frame = pd.DataFrame([t.model_dump() for t in transactions])[REQUIRED_COLUMNS]
    probabilities = pipeline.predict_proba(frame)[:, 1]
    return [
        Prediction(
            fraud_probability=float(p),
            is_fraud=bool(p >= threshold),
            threshold=threshold,
            model=name,
        )
        for p in probabilities
    ]
