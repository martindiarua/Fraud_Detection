# Model Card — Bank Transaction Fraud Detection

## 1. Model overview

| Field | Description |
|---|---|
| Model name | Bank Transaction Fraud Detection |
| Model type | Binary classification |
| Selected model | Random Forest |
| Model status | Research / benchmark model with an API inference interface |
| Version | Not recorded in the current metrics artifact |
| Prediction target | Whether a PaySim transaction is labelled fraudulent |
| Output | Fraud probability and threshold-based binary classification |
| Intended input | Pre-transaction information for a mobile-money transaction |
| Serving interface | FastAPI REST service |
| Latest evaluation artifact | `reports/latest_run/metrics.json` |

This model card describes the model selected in the latest recorded run. The system compares Logistic Regression, Random Forest, and LightGBM; Random Forest was selected as the best model in that run based on validation Average Precision.

## 2. Intended use

### Intended use cases

The model is intended to support research, development, and evaluation of automated transaction-screening workflows, including:

- Identifying transactions that resemble fraudulent patterns in the PaySim benchmark.
- Producing a fraud probability that a consuming application can use as one input to its review process.
- Demonstrating an end-to-end machine-learning inference workflow through a REST API.
- Supporting further validation and experimentation with transaction-risk models.

The model's output should be treated as a risk signal for review or additional verification. It should not independently authorize, decline, freeze, or reverse a financial transaction.

### Out-of-scope uses

The current model has not been validated for, and should not be represented as ready for:

- Autonomous approval or rejection of real payments.
- Production fraud decisions at a bank, payment processor, or fintech without independent validation.
- Credit scoring, customer eligibility, identity verification, or anti-money-laundering determinations.
- Decisions about an individual customer beyond the specific transaction-scoring task.
- Any use where the model's benchmark metrics are treated as guaranteed real-world performance.

## 3. Model development and training data

### Dataset

The latest run used the PaySim mobile-money transaction dataset. PaySim is a **simulated** financial transaction dataset. The latest metrics artifact records `"synthetic_data": false`, which means the run used the supplied PaySim CSV rather than the repository's separate synthetic-data generator. It does **not** mean the underlying PaySim transactions are real customer or bank transactions.

| Evaluation-set characteristic | Value |
|---|---:|
| Transactions evaluated | 1,272,524 |
| Fraud-labelled transactions | 1,643 |
| Legitimate transactions | 1,270,881 |
| Fraud prevalence | Approximately 0.129% |

The exact dataset release, source URL, download date, file checksum, and original dataset row count are not recorded in `metrics.json`. Record these details when producing a formally reproducible release.

### Target

The target field is `isFraud`:

- `0` — transaction labelled legitimate in PaySim.
- `1` — transaction labelled fraudulent in PaySim.

### Input features

The model uses five raw transaction fields:

| Feature | Meaning |
|---|---|
| `step` | Simulation time step, representing an hour |
| `type` | Transaction type |
| `amount` | Transaction amount |
| `oldbalanceOrg` | Origin account balance before the transaction |
| `oldbalanceDest` | Destination account balance before the transaction |

The API currently accepts these transaction types: `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, and `TRANSFER`.

### Excluded fields

The training configuration excludes:

- `newbalanceOrig`
- `newbalanceDest`
- `isFlaggedFraud`
- `nameOrig`
- `nameDest`

The post-transaction balance fields are excluded because they are only known after the transaction and can leak information unavailable at the intended prediction point. Account-name identifiers and the separate PaySim flag are also not used as model inputs.

### Engineered features

The fitted pipeline derives additional features from the five permitted raw inputs:

| Derived feature | Description |
|---|---|
| `Hour` | `step` modulo 24 |
| `Day` | Integer day index derived from `step` |
| `LogAmount` | Natural logarithm of `amount + 1` |
| `IsLargeTransaction` | Indicator that the amount exceeds 200,000 |
| `BalanceDiffOrig` | Origin pre-transaction balance minus transaction amount |
| `BalanceToAmount` | Origin pre-transaction balance divided by `amount + 1` |
| `DestinationEmpty` | Indicator that the destination pre-transaction balance is zero |
| `DrainsOrigAccount` | Indicator that a positive transaction amount approximately exhausts the origin balance |

The feature engineering and preprocessing steps are stored with the estimator in the fitted pipeline and are reused during inference.

## 4. Training methodology

The latest run used the following configuration:

| Setting | Value |
|---|---|
| Split strategy | Stratified |
| Random seed | 42 |
| Test fraction | 20% of the original dataset |
| Validation fraction | 15% of the non-test development partition |
| Training downsampling | Legitimate transactions capped at 150,000; all fraud examples retained |
| Imbalance strategy | `class_weight` |
| Hyperparameter search | `RandomizedSearchCV` |
| Search scoring | Average Precision |
| Cross-validation | 3-fold stratified cross-validation |
| Search iterations | Up to 6 candidates per model |
| Hyperparameter tuning subset | Up to 100,000 training rows |
| Threshold selection | Maximum F1-score on validation predictions |

The validation and test partitions retain the natural class distribution. Only the training partition is downsampled. Hyperparameter selection is performed on a stratified training subset, and the selected configuration is refitted on the full downsampled training partition.

### Candidate models

Three model families were evaluated:

1. Logistic Regression
2. Random Forest
3. LightGBM

The candidate with the highest validation Average Precision was selected. The selected decision threshold was also determined from validation predictions. The final reported metrics were then calculated on the held-out test partition.

## 5. Evaluation results

The following figures are taken from `reports/latest_run/metrics.json`. They describe the held-out test set for the latest recorded run.

### Selected model: Random Forest

| Metric | Result |
|---|---:|
| Average Precision | 0.99867 |
| ROC-AUC | 0.99986 |
| Precision at selected threshold | 100.00% |
| Recall at selected threshold | 99.76% |
| F1-score at selected threshold | 0.99878 |
| Selected threshold | 0.943195 |

### Confusion matrix at the selected threshold

|  | Predicted legitimate | Predicted fraud |
|---|---:|---:|
| Actual legitimate | 1,270,881 | 0 |
| Actual fraud | 4 | 1,639 |

At the selected threshold, the model identified 1,639 of the 1,643 fraud-labelled test transactions. It produced four false negatives and no false positives on this test set.

### Comparison with other candidate models

Each candidate's threshold below was selected independently using its validation predictions.

| Metric | Logistic Regression | Random Forest | LightGBM |
|---|---:|---:|---:|
| Average Precision | 0.99748 | **0.99867** | 0.99856 |
| ROC-AUC | 0.99985 | **0.99986** | 0.99980 |
| Precision | 98.61% | **100.00%** | **100.00%** |
| Recall | 99.45% | **99.76%** | 99.57% |
| F1-score | 0.99030 | **0.99878** | 0.99787 |
| Selected threshold | 0.98556 | 0.94320 | 0.999997 |

### Effect of threshold selection

For Random Forest, the default 0.5 threshold and the validation-selected threshold produced different precision/recall trade-offs on the same test set.

| Metric | Threshold 0.5 | Selected threshold |
|---|---:|---:|
| Precision | 90.20% | 100.00% |
| Recall | 99.76% | 99.76% |
| F1-score | 0.94740 | 0.99878 |
| False positives | 178 | 0 |
| False negatives | 4 | 4 |

The selected threshold is a benchmark result, not a universally appropriate business threshold. A deployment should choose its threshold using representative validation data and the organization's tolerance for missed fraud, false alerts, investigation cost, and customer friction.

## 6. Limitations and risks

### Simulated data and external validity

PaySim is simulated data. Its transaction patterns, fraud-generation process, class balance, and feature relationships may differ materially from those found in a real financial institution. Performance on this benchmark cannot establish performance on live transactions.

### Very strong benchmark results require further scrutiny

The reported results are exceptionally high. In particular, the selected Random Forest threshold produced no false positives on the held-out benchmark test set. This should be treated as a result to investigate and independently reproduce, not as evidence that false positives will not occur in production.

The engineered `DrainsOrigAccount` feature identifies transactions that approximately exhaust the origin balance. Although it is calculated from pre-transaction fields, it may capture a strong rule or artefact of the PaySim fraud-generation process. Its contribution and stability should be examined, including ablation testing and evaluation on independent data.

### Limited feature set

The model does not currently use a customer's transaction history, device information, IP/network signals, merchant context, account age, beneficiary history, or behavioural sequences. These may be important in real-world fraud detection.

### Evaluation design

The latest run uses a stratified random split, not a temporal holdout. Transactions from different points in the simulated timeline can therefore appear across partitions. A separate temporal evaluation is recommended to test performance on later, unseen periods and reduce the risk that random splitting overstates generalization.

### Probability interpretation

`fraud_probability` is the model's predicted score for the fraud class. The current evaluation does not establish that these probabilities are calibrated to real-world fraud frequencies. Do not interpret a score such as `0.90` as a verified 90% real-world chance of fraud without calibration and validation.

### Operational limitations

The model card does not establish production service-level performance. Latency, throughput under expected load, high availability, drift response, and recovery behaviour require separate operational testing and controls.

## 7. Fairness, privacy, and responsible use

The latest benchmark does not include a documented fairness assessment or subgroup performance analysis. The dataset and model have not been validated for demographic fairness or for differences in error rates across customer groups.

The five model inputs do not explicitly include names or direct personal identifiers. However, transaction amounts, balances, and transaction patterns can still be sensitive financial information. Any real deployment must apply appropriate data minimization, access controls, encryption, retention limits, audit logging, and applicable privacy and financial regulations.

A human review or separately governed decision policy should remain available for consequential transaction decisions. The model should not be the sole basis for adverse action against a customer.

## 8. Inference interface

The selected model is served through the repository's FastAPI application.

### Input

The `/predict` endpoint accepts a JSON array of one to 1,000 transactions. Each transaction contains:

```json
{
  "step": 10,
  "type": "TRANSFER",
  "amount": 5000.0,
  "oldbalanceOrg": 5000.0,
  "oldbalanceDest": 0.0
}
```

### Output

Each transaction receives a corresponding prediction:

```json
{
  "fraud_probability": 0.9987,
  "is_fraud": true,
  "threshold": 0.9432,
  "model": "Random Forest"
}
```

The values above are illustrative. The API returns predictions in the same order as the submitted transactions. The current response does not include a transaction identifier; the integrating application should preserve the request-to-response association.

The `is_fraud` field is `true` when the predicted fraud probability is greater than or equal to the threshold loaded with the selected model artifact.

## 9. Monitoring and maintenance recommendations

Before and after a live deployment, the model should be monitored for:

- Changes in transaction feature distributions.
- Changes in fraud prevalence and confirmed fraud outcomes.
- Precision, recall, false-positive rate, and false-negative rate once reliable labels become available.
- Performance across transaction types and relevant operational segments.
- Prediction latency, API errors, throughput, and service availability.
- Model and data version changes.

Retraining should not be triggered by an arbitrary calendar schedule alone. It should follow a governed process involving suitable new labelled data, data-quality checks, temporal and out-of-sample evaluation, approval, versioning, and a rollback plan.

These are recommendations; a production monitoring and retraining platform is not established by the current model implementation.

## 10. Model release and reproducibility information

The current `metrics.json` records the selected model, split strategy, imbalance strategy, sample counts, and evaluation metrics. It does not record all information required for a fully reproducible model release.

The following should be captured for each future release:

| Item | Current record |
|---|---|
| Model artifact version | Not recorded in `metrics.json` |
| Training timestamp | Not recorded in `metrics.json` |
| Source-code commit | Not recorded in `metrics.json` |
| Dataset version / checksum | Not recorded in `metrics.json` |
| Dependency lock / exact library versions | Not recorded in `metrics.json` |
| Selected model | Random Forest |
| Split strategy | Stratified |
| Imbalance strategy | `class_weight` |
| Random seed | 42, from training configuration |
| Evaluation report | `reports/latest_run/metrics.json` |

For traceability, store the model card alongside the exact model artifacts and evaluation report to which it refers. Update the card whenever the model, training data, feature contract, threshold, or evaluation protocol changes.

## 11. Ownership and references

**Project:** Bank Transaction Fraud Detection  
**Repository:** https://github.com/martindiarua/Fraud_Detection  
**Latest evaluation report:** `reports/latest_run/metrics.json`  
**Training configuration:** `src/config.py`  
**Feature engineering:** `src/feature_engineering.py`  
**Training workflow:** `src/workflow.py`  
**Evaluation and threshold selection:** `src/evaluation.py`  
**API implementation:** `src/api.py`

---

**Model-use statement:** This model is a PaySim-benchmarked fraud-screening prototype. Its benchmark results are not a guarantee of real-world fraud detection performance. Independent validation, risk assessment, security controls, operational monitoring, and an approved transaction decision policy are required before use in a live financial environment.
