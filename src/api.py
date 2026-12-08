"""Minimal FastAPI service for scoring transactions.

Run with:  uvicorn src.api:app --reload
Requires:  pip install -r requirements-api.txt   (and a trained model: python main.py train)

Authentication: set the FRAUD_API_KEY environment variable and every /predict call must send
it in the ``X-API-Key`` header. If the variable is not set the API is open (fine for local
development, not for a public deployment). /health stays open for platform health checks.
"""

import hmac
import os
from functools import lru_cache
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.responses import RedirectResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from src.predict import REQUIRED_COLUMNS, load_artifacts

app = FastAPI(title="Bank Transaction Fraud Detection", version="1.1.0")

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(provided: str | None = Security(_api_key_header)):
    """Reject requests without the right key when FRAUD_API_KEY is configured."""
    expected = os.environ.get("FRAUD_API_KEY")
    if not expected:
        return
    if provided is None or not hmac.compare_digest(provided.encode(), expected.encode()):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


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


@app.get("/", include_in_schema=False)
def root():
    """Send visitors of the bare URL to the interactive docs."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    try:
        _, threshold, name = _artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "status": "ok",
        "model": name,
        "threshold": threshold,
        "auth_required": bool(os.environ.get("FRAUD_API_KEY")),
    }


@app.post("/predict", response_model=list[Prediction], dependencies=[Depends(require_api_key)])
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