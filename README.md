# Full Data Preprocessing Pipeline: Loan Approval Dataset

A step-by-step data preprocessing project built while learning machine learning. It walks through a complete, leakage-safe preprocessing workflow on a loan approval dataset, from raw CSV to model-ready arrays.

> 📚 **Learning project:** This repository is a personal reference and a reusable template for future preprocessing tasks. Feedback and suggestions are welcome.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Pipeline Steps](#pipeline-steps)
- [Preprocessing Decisions](#preprocessing-decisions)
- [Key Takeaways](#key-takeaways)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Possible Improvements](#possible-improvements)
- [Using This as a Template](#using-this-as-a-template)

---

## Overview

The goal is to prepare a loan approval dataset so it can be fed into a classification model that predicts whether a loan will be approved (`Y`) or not (`N`).

The notebook covers:

- Loading and basic cleanup
- Train/test split (before any fitting, to avoid data leakage)
- Identifying numerical vs. categorical features
- Missing value imputation
- Outlier treatment (IQR capping)
- Categorical encoding (Label Encoding and One-Hot Encoding)
- Feature scaling with `StandardScaler`
- Handling class imbalance with SMOTE

## Dataset

- **File:** `loan.csv`
- **Task:** Binary classification, predict `loan_status` (`Y` → 1, `N` → 0)

| Column | Type | Description |
|---|---|---|
| `loan_id` | Identifier | Unique ID (dropped) |
| `gender` | Categorical | Applicant gender |
| `married` | Categorical | Marital status |
| `dependents` | Categorical (ordinal) | Number of dependents |
| `education` | Categorical | Graduate / Not Graduate |
| `self_employed` | Categorical | Self-employment status |
| `applicantincome` | Numerical | Applicant income |
| `coapplicantincome` | Numerical | Co-applicant income |
| `loanamount` | Numerical | Requested loan amount |
| `loan_amount_term` | Numerical | Loan term |
| `credit_history` | Numerical (binary) | Credit history meets guidelines or not |
| `property_area` | Categorical | Urban / Semiurban / Rural |
| `loan_status` | Target | Loan approved (`Y`) or not (`N`) |


## Pipeline Steps

| # | Step | What happens |
|---|------|--------------|
| 1 | **Setup** | Install and import libraries |
| 2 | **Data loading & cleanup** | Read CSV, lowercase column names, drop `loan_id`, map target `Y/N` → `1/0` |
| 3 | **Train/test split** | 80/20 split, stratified on the target (`random_state=72`) |
| 4 | **Column identification** | Separate numerical and categorical columns and decide an action for each |
| 5 | **Missing values** | Median for numerical, most frequent for categorical (fit on train only) |
| 6 | **Outlier treatment** | IQR-based capping on continuous features, bounds computed from train only |
| 7 | **Label encoding** | Binary/ordinal categorical columns |
| 8 | **One-hot encoding** | Multi-class nominal column (`property_area`) |
| 9 | **Standardization** | `StandardScaler` fit on train, applied to train and test |
| 10 | **Imbalanced data** | SMOTE applied to the (already scaled) training set only |

## Preprocessing Decisions

### Feature handling

| Column | Feature Type | Action |
|---|---|---|
| gender, married, education, self_employed | Nominal (binary) | Label Encoding |
| dependents | Ordinal | Label / Ordinal Encoding |
| property_area | Nominal (multi-class) | One-Hot Encoding |
| applicantincome, coapplicantincome, loanamount | Continuous | Outlier capping + Scaling |
| loan_amount_term | Discrete | Scaling (no capping) |
| credit_history | Binary | Keep as is |

### Outlier capping

| Column | Capped? | Reason |
|---|---|---|
| applicantincome | ✅ Yes | Strong right skew, extreme values |
| coapplicantincome | ✅ Yes | Many zeros and a few very large values |
| loanamount | ✅ Yes | Large values can dominate model learning |
| loan_amount_term | ❌ No | Discrete, domain-valid values (e.g. 120, 180, 240, 360) |
| credit_history | ❌ No | Binary feature, outliers don't exist |

**Rule of thumb:** cap outliers only on continuous numerical features, never on discrete or binary ones, and always handle missing values first.

## Key Takeaways

The main lessons this notebook is built around:

1. **Split first, preprocess after.** Every imputer, encoder, and scaler is fit on the training set only, then applied to the test set. This prevents data leakage.
2. **Outlier bounds come from training data.** The IQR boundaries are computed on train and reused for the test set.
3. **Scale before SMOTE.** SMOTE generates synthetic samples using distances between points, so features should be on a comparable scale first.
4. **Resample only the training set.** SMOTE is never applied to the test set, so evaluation reflects the real class distribution.
5. **Choose encoders by feature type.** Binary/ordinal columns get label encoding; multi-class nominal columns get one-hot encoding.
6. **Always validate data types manually.** Automatic type inference can be wrong (for example, a column that is already encoded).

## Getting Started

### Prerequisites

- Python 3.9+
- Jupyter Notebook / JupyterLab / VS Code / Google Colab

### Installation

Download or clone this repository, then install the dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn
```

> `OneHotEncoder(sparse_output=...)` requires scikit-learn **1.2 or newer**.

### Run

1. Put `loan.csv` in the project root.
2. Open the notebook:
   ```bash
   jupyter notebook full-data-preprocess.ipynb
   ```
3. Run all cells from top to bottom.

### Output

At the end of the notebook you will have:

- `X_train_processed`, `y_train_processed`: scaled and balanced training data
- `X_test_processed`, `y_test`: scaled test data with the original class distribution

These can be passed directly to a model, e.g. `LogisticRegression` or `RandomForestClassifier`.

## Project Structure

```
.
├── full-data-preprocess.ipynb   # Main notebook
├── loan.csv                     # Dataset (add your own copy)
└── README.md
```

## Possible Improvements

Ideas for taking this project further:

- Use `OrdinalEncoder` with an explicit category order (`"0" < "1" < "2" < "3+"`) for `dependents`, instead of relying on `LabelEncoder`'s alphabetical ordering
- Wrap the steps in a scikit-learn `Pipeline` / `ColumnTransformer` for cleaner, reusable code
- Compare SMOTE with class weights or other resampling methods
- Add a modelling section and evaluate with precision, recall, F1, and ROC-AUC rather than accuracy alone
- Add exploratory data analysis (distributions, correlations) before preprocessing

## Using This as a Template

To reuse this for another tabular dataset:

1. Change the file name and `target_col`.
2. Update the column table to match your features.
3. Adjust `outlier_cols`, `scale_cols`, and the encoding choices.
4. Keep the order: **split → impute → cap outliers → encode → scale → resample**.
