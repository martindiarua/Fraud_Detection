# System Architecture

## 1. Purpose

This document describes the architecture of the Bank Transaction Fraud Detection system: how transaction data is prepared, how machine-learning models are trained and evaluated, how trained artifacts are stored, and how the selected model is exposed to external applications through a REST API.

It documents the implementation currently present in this repository. Capabilities that are recommended for a live financial deployment but are not currently implemented are identified separately.

## 2. System at a glance

The system has two related workflows:

1. **Model development and artifact generation** — an offline workflow that loads PaySim data, prepares features, trains and evaluates candidate models, selects a model and decision threshold, and saves the resulting artifacts.
2. **Transaction inference** — an online workflow in which an external application submits transaction details to the FastAPI service and receives a fraud probability and classification.

The training workflow is not part of the request path. The API loads previously trained artifacts and uses them to score incoming transactions.

## 3. High-level architecture

```mermaid
flowchart TB
    subgraph OFFLINE["Offline model development"]
        A["PaySim CSV"] --> B["Data loading and validation"]
        B --> C["Column selection and target separation"]
        C --> D["Train / validation / test split"]
        D --> E["Training-only legitimate-transaction downsampling"]
        E --> F["Feature engineering"]
        F --> G["Preprocessing"]
        G --> H["Imbalance handling (configured strategy)"]
        H --> I["Model training and hyperparameter search"]
        I --> J["Validation-based model and threshold selection"]
        J --> K["Final test evaluation"]
        J --> L["Persist trained pipelines and thresholds"]
        K --> M["Metrics and evaluation reports"]
    end

    subgraph ONLINE["Online transaction inference"]
        N["Business application"] --> O["HTTP request"]
        O --> P["FastAPI /predict"]
        P --> Q["Request validation"]
        Q --> R["Load selected model artifacts"]
        R --> S["Fitted feature and preprocessing pipeline"]
        S --> T["Fraud probability"]
        T --> U["Apply stored decision threshold"]
        U --> V["JSON prediction response"]
        V --> N
    end

    L --> R
```

The diagram represents the repository's current logical architecture. It does not imply that a production message queue, database, model registry, monitoring platform, or redundant serving cluster is already present.

## 4. Offline model development workflow

### 4.1 Data ingestion

The training workflow reads the PaySim CSV dataset from:

```text
data/raw/paysim_fraud_detection_dataset.csv
```

The data loader reads the fields required by the model and the target:

| Field | Purpose |
|---|---|
| `step` | Transaction time step |
| `type` | Transaction type |
| `amount` | Transaction amount |
| `oldbalanceOrg` | Origin balance before the transaction |
| `oldbalanceDest` | Destination balance before the transaction |
| `isFraud` | Training target: legitimate (`0`) or fraudulent (`1`) |

The dataset is not included in the repository and must be supplied separately.

### 4.2 Column selection and leakage prevention

The preprocessing stage separates the target (`isFraud`) from the input features. Identifiers and fields not permitted as model inputs are excluded.

In particular, `newbalanceOrig` and `newbalanceDest` are excluded because they describe balances after the transaction and can reveal information that would not be available at the intended prediction point. `isFlaggedFraud`, `nameOrig`, and `nameDest` are also excluded.

The model's raw input feature contract is:

```text
step
type
amount
oldbalanceOrg
oldbalanceDest
```

### 4.3 Dataset splitting

The data is separated into training, validation, and test partitions. The implementation supports two strategies:

- **Stratified split:** random partitions that preserve the fraud proportion.
- **Temporal split:** partitions ordered by transaction `step`, with later observations assigned to later partitions.

The validation and test partitions retain the dataset's natural class distribution. Legitimate transactions are downsampled only in the training partition; all fraud examples in that partition are retained. This prevents the evaluation sets from being artificially balanced.

The default configuration uses a stratified split. A temporal split can be selected for time-ordered evaluation.

### 4.4 Feature engineering

The `FeatureEngineer` transformer creates additional features from the allowed pre-transaction fields:

| Feature | Description |
|---|---|
| `Hour` | Hour within the simulated day, derived from `step` |
| `Day` | Day index derived from `step` |
| `LogAmount` | Log-transformed transaction amount |
| `IsLargeTransaction` | Indicator for amounts above the configured large-transaction threshold |
| `BalanceDiffOrig` | Origin balance minus transaction amount |
| `BalanceToAmount` | Origin balance relative to transaction amount |
| `DestinationEmpty` | Indicator that the destination's pre-transaction balance is zero |
| `DrainsOrigAccount` | Indicator that the transaction approximately exhausts the origin balance |

These features are calculated inside the fitted pipeline so that training and inference use the same transformations.

### 4.5 Preprocessing and imbalance handling

The preprocessing transformer applies the configured transformations to the feature groups:

- Numeric features are standardized when scaling is enabled.
- Binary indicators are passed through.
- Transaction type is one-hot encoded, with unknown categories ignored by the encoder.

The training pipeline can use one of three imbalance strategies:

- `class_weight` — adjusts model weighting for the imbalanced target.
- `smote` — applies SMOTE within the training pipeline.
- `none` — applies no additional imbalance treatment.

Only the selected strategy is used for a given training run. When SMOTE is selected, it is part of the imbalanced-learn pipeline so it is applied within the training folds rather than to validation data.

### 4.6 Model training and selection

The project trains and compares:

- Logistic Regression
- Random Forest
- LightGBM

Hyperparameter search uses `RandomizedSearchCV` with repeated stratified cross-validation and Average Precision as the search scoring metric. The search can use a stratified subset of the training data to reduce computation; the best parameter configuration is then refitted on the full training partition.

### 4.7 Threshold selection and final evaluation

The fitted candidate models generate probabilities for the validation and test partitions.

The decision threshold is selected using validation predictions. The configured strategy can maximize F1-score or select the highest precision subject to a minimum recall target.

The best model is selected using validation Average Precision. The selected threshold is then used when evaluating that model on the untouched test partition. Test data is not used to choose the model or threshold.

The evaluation workflow records metrics and generates Precision-Recall curves, ROC curves, confusion matrices, and feature-importance reports.

## 5. Model artifacts and handoff to serving

After training, the workflow saves:

```text
models/
├── fraud_detection_logistic_regression.joblib
├── fraud_detection_random_forest.joblib
├── fraud_detection_lightgbm.joblib
└── thresholds.json
```

The exact set of model files depends on which models were trained.

The `.joblib` files contain fitted pipelines, including feature engineering, preprocessing, and the estimator. `thresholds.json` records the selected best model and the associated model thresholds and training-selection information.

Evaluation outputs are written to:

```text
reports/latest_run/
├── metrics.json
├── pr_curves.png
├── roc_curves.png
├── cm_*.png
└── feature_importance_*.png
```

The serving application needs the trained model files and `thresholds.json`. These artifacts are not committed to the repository by default; they must be made available to the deployment through the container image or a mounted model directory.

**Artifact trust:** Joblib model files use Python object serialization. Only load artifacts from trusted sources, and keep the training and serving dependency versions compatible.

## 6. Online inference workflow

### 6.1 External integration

An external business application sends one or more transactions to the service:

```http
POST /predict
Content-Type: application/json
X-API-Key: <configured-api-key>
```

The API accepts a JSON array of transaction objects. Each object contains the five raw input fields listed in the input contract. The endpoint accepts between 1 and 1,000 transactions per request.

### 6.2 Request validation

FastAPI and Pydantic validate each transaction before inference:

- `step` must be a non-negative integer.
- `type` must be one of `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, or `TRANSFER`.
- `amount`, `oldbalanceOrg`, and `oldbalanceDest` must be non-negative numbers.
- The request must contain at least one transaction.
- A request cannot contain more than 1,000 transactions.

Invalid request bodies are rejected before model inference.

### 6.3 Artifact loading

The API obtains the selected model name and threshold from `thresholds.json`, then loads the corresponding fitted pipeline. The artifact-loading function is cached in-process, so the model is not reloaded from disk for every request.

The model directory can be configured with the `FRAUD_MODEL_DIR` environment variable. By default, the service looks in the repository's `models/` directory.

### 6.4 Prediction

The validated transaction objects are converted into a DataFrame containing the required columns. The fitted pipeline applies the same feature engineering and preprocessing steps used during training, then calls the model's probability prediction method.

For each transaction:

```text
fraud_probability = model probability for the fraud class

is_fraud = fraud_probability >= selected_threshold
```

The threshold is loaded from the training artifacts. The API returns the probability, binary classification, threshold, and model name.

### 6.5 Response contract

A successful response is a JSON array, with one prediction per submitted transaction:

```json
[
  {
    "fraud_probability": 0.9987,
    "is_fraud": true,
    "threshold": 0.9432,
    "model": "Random Forest"
  }
]
```

The numeric probability above is illustrative, not a live prediction. The order of predictions corresponds to the order of transactions in the request. The current response does not return a transaction identifier; the integrating application should preserve the request-to-response ordering or maintain its own transaction identifiers.

## 7. API service

The API is implemented with FastAPI.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Redirects to the interactive API documentation |
| `GET` | `/health` | Checks whether the model artifacts can be loaded |
| `POST` | `/predict` | Scores one or more transactions |

Interactive API documentation is available at `/docs` when the service is running.

### Authentication behaviour

The service supports an API key through the `FRAUD_API_KEY` environment variable. When this variable is configured, prediction requests must provide the matching value in the `X-API-Key` header. The health endpoint remains available without the key for platform health checks.

If `FRAUD_API_KEY` is not configured, the prediction endpoint is open. This is suitable only for local development or controlled testing; a publicly accessible deployment must configure authentication or enforce equivalent protection at an API gateway.

### Error handling

| HTTP status | Current behaviour |
|---|---|
| `401` | Missing or invalid API key when API-key authentication is enabled |
| `413` | More than 1,000 transactions submitted in one request |
| `422` | Invalid request data or an empty transaction list |
| `503` | Required model or threshold artifacts are unavailable |

The health endpoint returns `503` when the required model artifacts cannot be loaded.

## 8. Deployment architecture

The repository includes a Docker image for running the API service.

```mermaid
flowchart TB
    A["External client / business application"] -->|"HTTPS through hosting layer"| B["Deployed container"]
    subgraph CONTAINER["Docker container"]
        C["Uvicorn application server"] --> D["FastAPI application"]
        D --> E["Request validation and API-key check"]
        E --> F["Prediction service"]
        F --> G["Loaded model pipeline"]
        G --> H["JSON prediction"]
    end
    I["Model artifacts: .joblib + thresholds.json"] --> G
    B --> J["Hosting platform or reverse proxy"]
```

The Docker image:

- Uses a slim Python base image.
- Installs the API dependencies and the OpenMP runtime needed by LightGBM.
- Copies the application source and model directory into the image.
- Runs the application as a non-root user.
- Exposes port `8000` by default and honours the `PORT` environment variable.
- Supports `FRAUD_MODEL_DIR` for configuring the model location.
- Defines a container health check against `/health`.

Model artifacts must exist when the image is built, or be mounted into the container at runtime. If artifacts are mounted, the mount should be read-only where practical.

The service can be hosted on a container-compatible platform or on a managed server. A public deployment should terminate HTTPS at the hosting layer or reverse proxy.

## 9. Runtime dependencies and configuration

| Configuration | Purpose |
|---|---|
| `PORT` | Port on which Uvicorn listens; defaults to `8000` |
| `FRAUD_MODEL_DIR` | Directory containing trained model and threshold artifacts |
| `FRAUD_API_KEY` | Optional API key; when set, it is required for `/predict` |

Training and API serving use separate dependency requirements files. The environment used to load serialized model artifacts should use compatible versions of the libraries used to train them. The repository provides `requirements-tested.txt` for the tested dependency set.

## 10. Testing and continuous integration

The project includes automated tests using pytest and linting using Ruff. GitHub Actions runs the checks across the configured Python versions.

The test suite covers key behaviours including feature engineering, data splitting, threshold selection, the training-to-prediction path, and API behaviour.

These checks provide development-time confidence. They do not replace load testing, security testing, deployment verification, or monitoring under real production traffic.

## 11. Current architecture boundaries

The following capabilities are **not currently implemented as part of this repository's serving architecture**. They should be treated as future production work rather than existing features.

| Capability | Current status / recommended direction |
|---|---|
| Persistent transaction database | Not included. The API scores requests in memory and does not persist submitted transactions. |
| Authentication | Optional API-key check is implemented. It is disabled when `FRAUD_API_KEY` is unset. |
| HTTPS | Expected to be provided by the hosting platform or reverse proxy; not terminated by the FastAPI application itself. |
| Rate limiting and abuse protection | Not implemented in the application. Add at a gateway or proxy. |
| Centralized logs and metrics | Not implemented as a monitoring stack. Add structured logs, request metrics, dashboards, and alerts. |
| Data and model drift monitoring | Not implemented. Define monitoring using representative production data and confirmed labels. |
| Automated retraining | Not implemented. Training is initiated through the project workflow/CLI. |
| Model registry and approval workflow | Not implemented. Add controlled artifact versioning, validation, approval, and promotion. |
| High availability and replicas | Not defined by the repository. Configure at the deployment/infrastructure layer. |
| Fallback decision service | Not implemented. The integrating business must define a safe timeout and unavailable-service policy before relying on the API. |
| Transaction-level idempotency and correlation IDs | Not implemented in the API contract. Consider adding identifiers and traceable request handling for business integrations. |

## 12. Production integration considerations

A fraud prediction should be treated as a decision-support signal, not as an instruction to approve or decline a payment by itself. The integrating business owns the transaction policy and should decide what happens at different risk levels.

Before processing live transactions, the deploying organization should:

1. Validate the model on representative, appropriately governed transaction data.
2. Confirm that input features are available at the moment a transaction is screened.
3. Choose thresholds based on the business cost of missed fraud and false alerts.
4. Configure authentication, HTTPS, network restrictions, and secret rotation.
5. Set request timeouts, retry limits, and a documented policy for API unavailability.
6. Load-test expected request volumes and batch sizes.
7. Monitor service health, latency, error rates, input distributions, and model outcomes.
8. Establish a process for reviewing confirmed fraud outcomes and approving new model versions.

Because the current benchmark uses simulated PaySim data, benchmark metrics must not be interpreted as guaranteed performance on live financial transactions.

## 13. Source-code responsibility map

| Component | Responsibility |
|---|---|
| `main.py` | Command-line entry point for training and prediction workflows |
| `src/config.py` | Central paths, feature definitions, model settings, and thresholds |
| `src/data_loader.py` | Reads the training dataset |
| `src/preprocessing.py` | Excludes unwanted columns, separates target, and builds preprocessing |
| `src/data_split.py` | Creates train, validation, and test partitions |
| `src/feature_engineering.py` | Creates transaction-derived features |
| `src/pipeline.py` | Assembles feature engineering, preprocessing, optional SMOTE, and estimator |
| `src/modeling.py` | Defines candidate models and parameter spaces |
| `src/training.py` | Performs hyperparameter search and final model fitting |
| `src/evaluation.py` | Evaluates model probabilities and selects decision thresholds |
| `src/workflow.py` | Orchestrates training, evaluation, artifact saving, and CSV prediction |
| `src/predict.py` | Loads persisted artifacts and generates predictions |
| `src/api.py` | Exposes health and prediction endpoints through FastAPI |
| `src/utils.py` | Shared persistence and utility functions |
| `src/plots.py` | Generates evaluation plots |
| `src/synthetic.py` | Generates PaySim-like data for smoke tests and development |
| `tests/` | Automated test suite |
| `Dockerfile` | Container build and API runtime configuration |

## 14. Architecture summary

The system separates model development from model serving. The offline workflow prepares data, trains and evaluates candidate pipelines, selects a model and threshold, and persists the resulting artifacts. The online API loads those artifacts and uses the fitted pipeline to score validated transaction requests.

This separation allows the prediction service to serve transactions without running model training for each request. It also creates a clear boundary for future improvements such as controlled model releases, production monitoring, resilient serving, and automated retraining.
