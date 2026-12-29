# Data and Model Documentation: Fraud Detection

| Field | Value |
|---|---|
| Owner | Martin Diarua |
| Version | 1.0 |
| Last updated | 29 December 2026 |
| Related | [Product Requirements Document](PRD.md) |
| Sources of truth | `src/`, `reports/latest_run/metrics.json`, `models/thresholds.json`, `notebooks/Fraud_Detection.ipynb` |

Metrics are copied from committed project files. The models were not retrained for this document.

## 1. Dataset

| Property | Value |
|---|---|
| Name | Synthetic Financial Datasets For Fraud Detection (PaySim) |
| Source | https://www.kaggle.com/datasets/ealaxi/paysim1 |
| Type | Simulated mobile-money transactions |
| Rows | 6,362,620 |
| Columns | 11 |
| Fraud rate | About 0.13% |
| Local path | `data/raw/paysim_fraud_detection_dataset.csv` (not committed) |

### 1.1 Data dictionary

| Column | Type | Description | Used by model |
|---|---|---|---|
| `step` | integer | Simulation hour | Yes |
| `type` | category | `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER` | Yes |
| `amount` | float | Transaction amount | Yes |
| `nameOrig` | string | Sender identifier | No: identifier |
| `oldbalanceOrg` | float | Sender balance before | Yes (see section 7) |
| `newbalanceOrig` | float | Sender balance after | No: leakage |
| `nameDest` | string | Recipient identifier | No: identifier |
| `oldbalanceDest` | float | Recipient balance before | Yes (see section 7) |
| `newbalanceDest` | float | Recipient balance after | No: leakage |
| `isFraud` | 0 / 1 | Fraud label | Target |
| `isFlaggedFraud` | 0 / 1 | Simulator's rule-based flag | No |

### 1.2 Exploratory findings

These come from the notebook's random sample of 300,000 rows, not the full dataset.

| Type | Legitimate | Fraud | Fraud rate |
|---|---|---|---|
| CASH_OUT | 105,291 | 179 | 0.17% |
| PAYMENT | 101,165 | 0 | 0% |
| CASH_IN | 66,221 | 0 | 0% |
| TRANSFER | 25,039 | 209 | 0.83% |
| DEBIT | 1,896 | 0 | 0% |
| **Total** | **299,612** | **388** | **0.13%** |

- No duplicate rows and no missing values.
- Amounts are heavily skewed: median about 75,526, maximum about 53.7 million.
- `type` is significantly associated with fraud (chi-square, p ≈ 1.6e-255).

## 2. Feature engineering

| Feature | Definition |
|---|---|
| `Hour` | `step % 24` |
| `Day` | `step // 24` |
| `LogAmount` | `log1p(amount)` |
| `IsLargeTransaction` | `amount > 200,000` |
| `BalanceDiffOrig` | `oldbalanceOrg - amount` |
| `BalanceToAmount` | `oldbalanceOrg / (amount + 1)` |
| `DestinationEmpty` | `oldbalanceDest == 0` |
| `DrainsOrigAccount` | `amount > 0` and the amount equals the sender balance (±0.01) |

**Preprocessing:** numeric columns are standardised for Logistic Regression only. Binary features pass through. `type` is one-hot encoded and unknown values are ignored.

## 3. Data splits (production run)

| Split | Rows | Fraud cases | Purpose |
|---|---|---|---|
| Train | 155,584 | 5,584 | Fit models; legitimate rows capped at 150,000 |
| Validation | 763,515 | 986 | Select thresholds and best model |
| Test | 1,272,524 | 1,643 | Final evaluation |

Test figures are recorded in `metrics.json`. Train and validation figures are derived from the split code and dataset totals (8,213 frauds).

The run used a stratified random split with seed 42. Validation and test keep the natural fraud rate.

## 4. Training configuration

| Setting | Value |
|---|---|
| Imbalance handling | `class_weight="balanced"` (no SMOTE) |
| Search | Randomised search, up to 6 candidates per model |
| Cross-validation | Stratified 3-fold |
| Scoring | Average precision |
| Tuning sample | 100,000 rows, then refit on the full training set |
| Threshold rule | Maximise F1 on validation |

## 5. Production-run models

### 5.1 Hyperparameters and selection

| Model | Best parameters | CV AP | Validation AP | Threshold |
|---|---|---|---|---|
| Logistic Regression | `C=10` | 0.9975 | 0.9993 | 0.985556 |
| **Random Forest (selected)** | `n_estimators=150`, `max_depth=12`, `min_samples_leaf=3` | 0.9985 | 1.0000 | 0.943195 |
| LightGBM | `n_estimators=200`, `learning_rate=0.1`, `num_leaves=31`, `subsample=0.8`, `colsample_bytree=1.0` | 0.9980 | 0.9999 | 0.999997 |

Values are rounded to four decimals.

### 5.2 Test performance at tuned thresholds

| Model | Precision | Recall | F1 | Avg. precision | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9861 | 0.9945 | 0.9903 | 0.9975 | 0.9999 |
| **Random Forest** | 1.0000 | 0.9976 | 0.9988 | 0.9987 | 0.9999 |
| LightGBM | 1.0000 | 0.9957 | 0.9979 | 0.9986 | 0.9998 |

| Model | True negatives | False positives | False negatives | True positives |
|---|---|---|---|---|
| Logistic Regression | 1,270,858 | 23 | 9 | 1,634 |
| **Random Forest** | 1,270,881 | 0 | 4 | 1,639 |
| LightGBM | 1,270,881 | 0 | 7 | 1,636 |

### 5.3 Test performance at threshold 0.5

| Model | Precision | Recall | F1 | False positives | False negatives |
|---|---|---|---|---|---|
| Logistic Regression | 0.8576 | 0.9970 | 0.9220 | 272 | 5 |
| Random Forest | 0.9020 | 0.9976 | 0.9474 | 178 | 4 |
| LightGBM | 0.9715 | 0.9976 | 0.9844 | 48 | 4 |

All three models reach precision 1.0000 at recall levels of at least 0.80, 0.90 and 0.95.

### 5.4 Leading features

Importance measures differ between models, so compare rankings only within a model.

| Model | Measure | Top five |
|---|---|---|
| Random Forest | Impurity importance | `DrainsOrigAccount`, `BalanceDiffOrig`, `BalanceToAmount`, `oldbalanceOrg`, `amount` |
| LightGBM | Split count | `oldbalanceDest`, `amount`, `step`, `BalanceDiffOrig`, `oldbalanceOrg` |
| Logistic Regression | Absolute coefficient | `DrainsOrigAccount`, `type_CASH_IN`, `type_PAYMENT`, `type_TRANSFER`, `type_CASH_OUT` |

## 6. Baseline models (original notebook, superseded)

**Setup:** 300,000-row sample; 80/20 stratified split (60,000 test rows, 78 frauds); SMOTE and balanced class weights together; grid search scored on F1; threshold 0.5. Engineered features were created but dropped before modelling.

| Model | Best parameters | CV F1 | Precision | Recall | F1 | Avg. precision | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | `C=10`, `solver=lbfgs` | 0.033 | 0.02 | 0.95 | 0.03 | 0.127 | 0.9837 |
| Random Forest | `n_estimators=100`, `max_depth=20`, `min_samples_split=2` | 0.410 | 0.28 | 0.74 | 0.41 | 0.702 | 0.9899 |

The baseline and production runs use different samples and test sets, so the comparison is indicative only. The original PDF report mentions 5-fold cross-validation, while the notebook code uses 3 folds.

## 7. Limitations and risks

- **Possible simulator artefacts.** Published copies of the PaySim description note that fraudulent transactions are cancelled and advise against all four balance columns, including the two used here. Near-perfect scores should be treated with caution until tested without balance-derived features.
- **Synthetic data.** Results do not establish performance on real transactions.
- **Random split.** The committed results do not test performance on future transactions.
- **Uncalibrated scores.** Class weighting distorts probabilities; the very high thresholds reflect this.
- **No customer context.** There is no history, device, location or velocity information.
- **Fairness.** The data has no demographic attributes, so bias across customer groups has not been assessed.

**Intended use:** learning, demonstration and prototyping. **Not intended:** automated decisions about real customers or funds.

## 8. Artefacts and reproduction

| Artefact | Location | Committed |
|---|---|---|
| Random Forest model | `models/fraud_detection_random_forest.joblib` | Yes |
| Logistic Regression and LightGBM models | `models/` after training | No |
| Thresholds and parameters | `models/thresholds.json` | Yes |
| Metrics and plots | `reports/latest_run/` | Yes |

```bash
pip install -r requirements.txt
python main.py train                   # reproduce the stratified run
python main.py train --split temporal  # recommended additional check
```

A training run overwrites `models/` and `reports/latest_run/`, so copy the current results first.

## 9. Monitoring (Proposed)

| Signal | Trigger for review |
|---|---|
| Input distributions and transaction-type mix | Material shift from training data |
| Share of transactions flagged | Sustained unexplained change |
| Precision from reviewed alerts | Falls below the agreed target |
| Recall from confirmed fraud cases | Falls below the agreed target |

Version the data, code, model and thresholds together for every release.
