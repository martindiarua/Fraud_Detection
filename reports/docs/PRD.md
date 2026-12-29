# Product Requirements Document: Fraud Detection Service

| Field | Value |
|---|---|
| Owner | Martin Diarua |
| Status | Draft for review |
| Version | 1.0 |
| Last updated | 29 December 2026 |
| Repository | https://github.com/martindiarua/Fraud_Detection |
| Related | [Data and Model Documentation](DATA_DOCUMENTATION.md) |

Items marked **(Proposed)** are targets or requirements suggested by this document. They are not yet implemented or agreed.

## 1. Summary

A machine learning service that scores mobile-money transactions for fraud. It returns a fraud score and a flag, through a command-line tool and a REST API.

The current release is a **demonstration system** trained on simulated PaySim data. It is not approved for decisions on real money.

## 2. Problem

Fraud is about 0.13% of transactions. A model that flags nothing is over 99.8% accurate and useless. Teams need to catch fraud while keeping false alerts low enough to review.

## 3. Users

| User | Need |
|---|---|
| Fraud analyst | A short, reliable list of suspicious transactions |
| Integrating developer | A stable API with a clear input contract |
| ML engineer | Reproducible training, evaluation and release |
| Operator | Health checks, access control and deployable containers |

## 4. Goals and non-goals

**Goals**

- Score a transaction using only information available before it completes.
- Report honest performance at the natural fraud rate.
- Make training, scoring and serving repeatable.

**Non-goals (this release)**

- Blocking or reversing transactions automatically
- Customer history, device or network features
- Automated retraining
- A case-management interface

## 5. Success metrics

| Metric | Proposed release gate | Current (Random Forest, simulated test set) |
|---|---|---|
| Average precision | ≥ 0.90 | 0.9987 |
| Recall at tuned threshold | ≥ 0.90 | 0.9976 |
| Precision at tuned threshold | ≥ 0.80 | 1.0000 |
| API latency, p95, single transaction | ≤ 200 ms | Not measured |
| Availability | ≥ 99.5% monthly | Not measured |

All targets are **(Proposed)**. The current figures come from simulated data and a random split, so they do not predict real-world performance.

## 6. Functional requirements

| ID | Requirement | Priority | Status |
|---|---|---|---|
| FR-01 | Train Logistic Regression, Random Forest and LightGBM from one CLI command | Must | Implemented |
| FR-02 | Support `class_weight`, `smote` and `none` imbalance strategies | Should | Implemented |
| FR-03 | Support stratified and temporal splits | Must | Implemented |
| FR-04 | Tune each decision threshold on a validation set | Must | Implemented |
| FR-05 | Select the best model by validation average precision | Must | Implemented |
| FR-06 | Save models, thresholds, metrics and plots | Must | Implemented |
| FR-07 | Score a CSV file and write the results | Must | Implemented |
| FR-08 | Score 1 to 1,000 transactions through `POST /predict` | Must | Implemented |
| FR-09 | Report service and model status through `GET /health` | Must | Implemented |
| FR-10 | Require an API key when `FRAUD_API_KEY` is set | Must | Implemented |
| FR-11 | Refuse to start in production without an API key | Must | **(Proposed)** |
| FR-12 | Record a model version with every prediction | Must | **(Proposed)**: only the model name is returned |
| FR-13 | Explain the main reasons for each flag | Should | **(Proposed)** |

## 7. API contract

### `POST /predict`

Header: `X-API-Key` (required when `FRAUD_API_KEY` is set).

Request body: a JSON array.

```json
[{"step": 10, "type": "TRANSFER", "amount": 5000,
  "oldbalanceOrg": 5000, "oldbalanceDest": 0}]
```

| Field | Type | Rule |
|---|---|---|
| `step` | integer | ≥ 0; hour of the simulation |
| `type` | string | `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT` or `TRANSFER` |
| `amount` | number | ≥ 0 |
| `oldbalanceOrg` | number | ≥ 0 |
| `oldbalanceDest` | number | ≥ 0 |

Response: one object per transaction, in request order, with `fraud_probability`, `is_fraud`, `threshold` and `model`.

`fraud_probability` is an uncalibrated model score. Do not read it as a true likelihood.

| Status | Meaning |
|---|---|
| 200 | Scored |
| 401 | Missing or wrong API key |
| 413 | More than 1,000 transactions |
| 422 | Invalid or empty input |
| 503 | No trained model available |

### `GET /health`

Open without a key. Returns `status`, `model`, `threshold` and `auth_required`, or 503 if no model is loaded.

## 8. Non-functional requirements

| Area | Requirement | Status |
|---|---|---|
| Quality | Lint and tests pass in CI on Python 3.11, 3.12 and 3.13 | Implemented |
| Portability | Docker image with health check, non-root user and configurable port | Implemented |
| Reproducibility | Fixed random seed (42) | Implemented |
| Reproducibility | Pinned, matching versions for training and serving | **(Proposed)** |
| Security | TLS and rate limiting at a gateway | **(Proposed)** |
| Security | Load model files only from trusted, verified sources | **(Proposed)**: add checksum verification |
| Observability | Structured logs, latency, error rate and alert rate | **(Proposed)** |
| Privacy | Do not log account identifiers or balances in plain text | **(Proposed)** |

## 9. Release readiness

| Gate | State |
|---|---|
| Automated tests pass | Met (37 tests, Python 3.13, 29 December 2026) |
| Temporal-split evaluation published | Open |
| Evaluation without balance-derived features published | Open |
| Validation on real, representative data | Open |
| Docker Python version covered by CI | Open (image uses 3.14) |
| Monitoring and rollback plan | Open |

## 10. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Scores depend on simulator artefacts in balance columns | Results fail on real data | Retrain without them and compare |
| Random split mixes past and future | Optimistic results | Use `--split temporal` |
| Library version mismatch with the saved model | Load failure or changed behaviour | Pin versions |
| Fraud patterns change | Missed fraud | Monitor drift and retrain |
| False positives on legitimate customers | Customer harm | Human review before any action |

## 11. Roadmap (Proposed)

1. **Validate:** temporal split and feature ablation.
2. **Harden:** pinned versions, mandatory authentication, logging, model versioning.
3. **Pilot:** shadow mode on real data, with no customer impact.
4. **Operate:** calibration, explanations, drift alerts and a retraining process.

## 12. Open questions

- What does a missed fraud cost compared with a false alert?
- How many alerts can reviewers handle each day?
- Are account balances reliably available at scoring time?
- Which regulations apply to automated fraud decisions in the target market?
