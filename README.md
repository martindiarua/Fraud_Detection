# Fraud Detection System
**Intelligent transaction screening for faster, more reliable fraud detection.**

An API-exposed fraud detection system designed to help financial institutions, fintech platforms, payment providers and digital businesses identify potentially fraudulent transactions before they result in financial losses.

The system evaluates transaction information, assigns a fraud risk prediction, and provides a foundation for integrating automated fraud screening into existing workflows.

---

## Overview

Fraudulent transactions can result in financial losses, operational disruptions and reduced customer confidence. As transaction volumes increase, manually reviewing every transaction becomes impractical.

This system provides an automated approach to transaction screening using machine learning.

It analyzes transaction characteristics and identifies patterns associated with fraudulent activity. Businesses can integrate its prediction service into their existing applications through a **REST API** without having to implement or maintain the underlying machine learning pipeline themselves.

The system is designed around three objectives:
- **Fraud identification:** Detect potentially high sensitive fraudulent transactions.
- **Operational efficiency:** Reduce unnecessary manual reviews by improving the precision of fraud alerts.
- **Integration flexibility:** Make fraud screening accessible to existing business applications through an API.

---

## How It Works

A transaction is submitted to the fraud detection service through an API request.
The system processes the transaction, evaluates its characteristics using the deployed machine learning model, and returns a fraud prediction with an associated risk score.

The integrating business can use this result to determine how the transaction should be handled within its existing workflow.

**Typical applications include:**

- Flagging suspicious transactions for investigation.

- Triggering additional transaction verification.

- Routing high-risk transactions for manual review.

- Supporting automated fraud prevention policies.

The system provides predictions; the business retains control over what happens next.

---

## Performance
The latest evaluation was conducted on three different machine learning models; **Logistic Regression**, **Random Forest**, **LightGBM** using the [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) mobile-money transaction dataset.

The selected **Random Forest** model achieved the following results:

| Performance Indicator | Results | 
|---|---|
| Precision| 100%|
| Recall| 99.76%|
| F1-Score| 99.88%|
| ROC-AUC| 99.99%|
| Average Precision| 99.87%|
| Fraud Cases Detected| 1,639/1,643|
| False Positive Predictions| 0|

The evaluation covered 1,272,524 transactions, including 1,643 fraudulent ones.

These results demonstrate strong benchmark performance, particularly in identifying fraudulent transactions while limiting false alerts.

**Performance disclaimer:** These figures represent evaluation results on the simulated PaySim dataset. They should not be interpreted as guaranteed performance on live financial transactions. Validation against representative business transaction data is necessary before operational use.

---

## Integration

The system exposes its prediction functionality through a **REST API**, allowing external applications to submit transaction information and receive fraud assessments.
### Integration workflow
- Your application captures a transaction.
- Transaction information is submitted to the fraud detection API.
- The system evaluates the transaction.
- A prediction and risk assessment are returned.
- Your application applies its configured transaction-handling policy.

The service supports individual and batch transaction prediction.

---
### API Access

Once deployed, the API provides interactive documentation for developers.

- API documentation: `/docs`

- Health check: `/health`

- Transaction prediction: `/predict`

The service is deployed using `Docker`.

---

### Deployment

The system is containerized to support consistent deployment across compatible environments.
It can be hosted on cloud infrastructure or private server environments, depending on the integrating organization's requirements.

The deployment package includes:

- Machine learning inference service.

- REST API interface.

- Persisted trained models.

- Configurable model selection and decision thresholds.

- Health-check endpoint.

- Automated software testing and continuous integration.

---

## API Request & Response Format
### Request (Input)
- **Endpoint:** `POST/predict`
- **Content-type:** `application/json`

Each request should contain one or more transactions with a maximum  of 1,000 transactions per request.

**Format:** 
```JSON
[
  {
    "step": 10,
    "type": "TRANSFER",
    "amount": 5000.00,
    "oldbalanceOrg": 5000.00,
    "oldblanceDest": 0.00
  }
]
```
* Supported transaction types: **CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER**
* All numeric fields must be non-negative

### Response (Output)
A successful request returns an array containing the prediction for each submitted transaction.

**Format:**
```JSON
[
  {
    "fraud_probability": 0.9987,
    "is_fraud": true,
    "threshold": 0.9432,
    "model": "Random Forest"
  }
]
```
*NB:* The values are for illustrative purposes only.

Refer to `report/Fraud_Detection_Report.pdf` for parameter definition.
### Error Response
| HTTP Status| Description|
|---|---|
|401|Invalid API Key|
|413| Request exceeds the 1,000 limit|
|422| Invalid or empty input|
|503| Model artifact unavailable|

---

### Reliability and Operational Considerations

Fraud detection is a business-critical service. 
Its integration should account for service availability, transaction processing reliability and operational monitoring.

The current implementation provides an API health-check endpoint and automated tests.

For production environments, additional controls such as API authentication, rate limiting, centralized logging, monitoring, model drift detection and service redundancy should be implemented on the hosting workflow.

The integrating application should also maintain an appropriate transaction-handling policy for situations where the prediction service is unavailable.

Such fallback mechanism might include: 
- Local models
- Rule-based logic

Fraud screening should not become an uncontrolled single point of failure in a payment workflow.

---
## Known limitations

- PaySim is simulated data. Strong results here do not guarantee performance on real banking data.
- Fraud in PaySim is easy to spot from account-draining behaviour; a real system would need customer history, device and network features, and ongoing monitoring for drift.

---

## Technology

The system is built using:

- Python
- Scikit-learn
- LightGBM
- Pandas and NumPy
- FastAPI
- Docker
- Pytest
- GitHub Actions

---
### Project Status

The project currently provides a trained fraud detection pipeline, persisted machine learning models, a prediction API, Docker deployment support and automated tests.

It is an actively developed solution. Deployment into a live financial environment requires organization-specific validation, security controls, monitoring and reliability engineering.

---
### Contact

**`Martin Diarua`** | ***Machine Learning Practitioner***

**GitHub:** [martindiarua](https://github.com/martindiarua)

**LinkedIn:** [Connect on LinkedIn](https://linkedin.com/in/MDiarua)

---
