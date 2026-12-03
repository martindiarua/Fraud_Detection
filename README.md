# Bank Transaction Fraud Detection

Machine-learning pipeline that detects fraudulent mobile-money transactions in the
[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) dataset. Originally completed as
**Project 2** of the DecodeLabs Data Science Industrial Training Program, then reworked to fix
modelling issues and add tests, CI, a CLI and an API.

Fraud is extremely rare (about 0.13% of transactions), so the project is built around honest
evaluation of a heavily imbalanced problem rather than accuracy.

---

## What changed in this version

| Area | Before | Now |
|---|---|---|
| Engineered features | Created, then silently dropped by `ColumnTransformer` (`remainder="drop"`) | All engineered features reach the model; a regression test guards this |
| Data | Random 300k-row sample (about 388 frauds) | Full dataset; all frauds kept, legitimate rows capped **in training only** |
| Evaluation data | About 78 frauds in the test set | Validation and test keep the real fraud prevalence, so precision is realistic |
| Imbalance handling | SMOTE **and** `class_weight="balanced"` stacked | One strategy at a time: `class_weight` (default), `smote` or `none` |
| Models | Logistic Regression, Random Forest | Adds **LightGBM** |
| Tuning | Grid with a single value for most parameters, scored on F1 at 0.5 | Randomized search, repeated stratified CV, scored on **average precision** |
| Threshold | Fixed at 0.5 | Chosen on a separate validation set (maximise F1, or best precision at a target recall) |
| Metrics | Precision, recall, F1, ROC-AUC | Adds average precision, precision at fixed recall, tuned-vs-0.5 comparison, PR curves |
| Split | Random only | Random stratified **or temporal** (`--split temporal`) |
| Interface | `python main.py` only | CLI (`train`, `predict`), FastAPI service |
| Quality | No tests, unpinned requirements | 34 tests, GitHub Actions CI, bounded and tested requirement versions |

---

## Dataset

Download **Synthetic Financial Datasets For Fraud Detection** (PaySim) from Kaggle and save it as:

```
data/raw/paysim_fraud_detection_dataset.csv
```

The file is not committed because of its size. Target: `isFraud` (0 = legitimate, 1 = fraud).
Fraud only occurs in `TRANSFER` and `CASH_OUT` transactions.

`newbalanceOrig` and `newbalanceDest` are deliberately **not used**: they are recorded after the
transaction and leak the label.

---

## Quick start

```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt

# Try the whole pipeline without the dataset (generated data, tiny search)
python main.py train --synthetic 20000 --quick

# Real run (needs the PaySim CSV)
python main.py train
```

Training writes:

- `models/*.joblib` and `models/thresholds.json` (tuned thresholds and the best model)
- `reports/latest_run/metrics.json` plus PR/ROC curves, confusion matrices and feature importances

Useful options:

```bash
python main.py train --models "Random Forest" LightGBM
python main.py train --imbalance smote          # compare imbalance strategies
python main.py train --split temporal           # train on earlier steps, test on later ones
python main.py train --sample 500000            # quick experiment on a random row sample
python main.py train --jobs 2                   # fewer parallel workers if you run low on RAM
```

**Runtime.** Training prints progress per model. The search runs on a 100k-row subsample and the
best settings are refitted on the full training set (about 150k legitimate rows plus every fraud).
On generated data of that size the whole run takes about 3 minutes on one worker; real data is
slower, so expect minutes rather than hours. Random Forest is the slowest model. If it still takes
too long, run `--models LightGBM` first. Each search worker holds its own copy of the data, so
`--jobs` is capped at 4 by default.

Score new transactions (CSV with `step,type,amount,oldbalanceOrg,oldbalanceDest`):

```bash
python main.py predict --input new.csv --output scored.csv
```

### API

```bash
pip install -r requirements-api.txt
uvicorn src.api:app --reload
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '[{"step": 10, "type": "TRANSFER", "amount": 5000, "oldbalanceOrg": 5000, "oldbalanceDest": 0}]'
```

Endpoints: `GET /health`, `POST /predict` (up to 1000 transactions per request).
Interactive docs are served at `/docs`.

---

## Deployment

The API loads the trained files from `models/` (`*.joblib` and `thresholds.json`). They are
git-ignored, so **train first**, then ship them with the service.

### Docker

```bash
python main.py train                 # creates models/
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```

Or keep the models outside the image and mount them:

```bash
docker run -p 8000:8000 -v "$(pwd)/models:/app/models:ro" fraud-api
```

Check it with `curl localhost:8000/health`. It returns `503` if no model was baked in or mounted,
and the container healthcheck reports unhealthy in that case. The container honours `PORT`
(used by Render, Cloud Run and similar hosts) and `FRAUD_MODEL_DIR`.

### Hosting options

- **Render / Railway / Fly.io:** simplest. Connect the repo (or push the image) and set the
  port; models must be inside the image or on an attached volume.
- **Google Cloud Run / AWS App Runner:** build the image, push it to the registry, deploy it;
  scales to zero when idle.
- **VPS:** run the container with `--restart unless-stopped` behind Nginx or Caddy for HTTPS.

### Before real traffic

- **No authentication is built in.** Add an API key check or put the service behind a gateway.
- **Match library versions** between training and serving (the model is a pickle); the image
  installs the ranges in `requirements.txt`, so pin to `requirements-tested.txt` for exact parity.
- **Never load model files from sources you do not control.**
- **Monitor** the share of flagged transactions and input distributions; retrain when they drift.
- PaySim is simulated data, so treat this as a demonstration, not a production fraud system.

---

## Project structure

```
├── main.py                  CLI: train / predict
├── src/
│   ├── config.py            all paths, features, search spaces and thresholds
│   ├── data_loader.py       reads only the needed CSV columns
│   ├── data_split.py        train / validation / test (stratified or temporal)
│   ├── feature_engineering.py   FeatureEngineer transformer
│   ├── preprocessing.py     ColumnTransformer
│   ├── modeling.py          model definitions and search spaces
│   ├── pipeline.py          feature engineering -> preprocessing -> [SMOTE] -> model
│   ├── training.py          randomized search with repeated stratified CV
│   ├── evaluation.py        metrics and threshold selection
│   ├── plots.py             PR / ROC curves, confusion matrices, feature importance
│   ├── workflow.py          train / predict orchestration
│   ├── predict.py           scoring with saved models
│   ├── api.py               FastAPI service
│   └── synthetic.py         generated PaySim-like data for tests and smoke runs
├── Dockerfile               container image for the API
├── tests/                   pytest suite
├── notebooks/Fraud_Detection.ipynb   original exploratory analysis (EDA)
├── reports/                 original report and figures; new runs go to reports/latest_run/
├── .github/workflows/ci.yml lint + tests on Python 3.11 / 3.12 / 3.13
└── requirements*.txt
```

### Workflow

```
Raw CSV -> drop leaky columns -> split (test / validation / train)
        -> downsample legitimate rows (train only)
        -> FeatureEngineer -> ColumnTransformer (scale, passthrough, one-hot)
        -> [SMOTE, optional] -> model
        -> RandomizedSearchCV (repeated stratified CV, average precision)
        -> pick threshold on validation -> evaluate once on test
```

---

## Features

Engineered by `FeatureEngineer` (all use only pre-transaction information):

| Feature | Meaning |
|---|---|
| `Hour`, `Day` | time of day / day derived from `step` |
| `LogAmount` | log of the amount (reduces skew) |
| `IsLargeTransaction` | amount above 200,000 |
| `BalanceDiffOrig` | origin balance minus amount |
| `BalanceToAmount` | origin balance relative to the amount |
| `DestinationEmpty` | destination account had a zero balance |
| `DrainsOrigAccount` | the transaction empties the origin account |

---

## Results

**Baseline (original notebook version).** 300k-row sample, 78 frauds in the test set, features
silently dropped, threshold 0.5:

| Model | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|
| Logistic Regression | 0.02 | 0.95 | 0.03 | 0.13 |
| Random Forest | 0.28 | 0.74 | 0.41 | 0.70 |

**This version.** The numbers for the improved pipeline have to come from a run on the real
dataset, which was not available when the code was written. Run `python main.py train` and read
`reports/latest_run/metrics.json`; add the table here. Tests and smoke runs use generated data,
and metrics from that data say nothing about real-world performance.

How to read the output: judge models by **average precision** and by **precision at a fixed recall**
(e.g. "at 90% recall, how many alerts are real fraud?"), not by accuracy.

---

## Tests and CI

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The suite covers feature engineering, the regression for the dropped-features bug, split
correctness (no overlap, test prevalence preserved, temporal ordering), threshold selection,
the train-to-predict round trip and the API. GitHub Actions runs lint and tests on Python
3.11, 3.12 and 3.13.

`requirements.txt` uses bounded version ranges; `requirements-tested.txt` lists the exact
versions the suite was run against.

---

## Known limitations

- PaySim is simulated data. Strong results here do not guarantee performance on real banking data.
- Fraud in PaySim is easy to spot from account-draining behaviour; a real system would need
  customer history, device and network features, and ongoing monitoring for drift.
- Model files are pickled with `joblib`: load only models you trained yourself, with the same
  library versions.
- The exploratory notebook is the original and still contains the old modelling cells; the
  maintained code lives in `src/`.

## Possible next steps

SHAP explainability, calibration of probabilities, cost-sensitive threshold (cost of a missed
fraud versus a false alarm), Docker, MLflow experiment tracking.

---

## Author

**Martin Diarua**. Completed as part of the DecodeLabs Industrial Training Program.
