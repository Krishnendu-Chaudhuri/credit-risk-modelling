# Risk at First Sight: LendingClub Default-Risk Prediction and Origination Screening

A self-contained Jupyter notebook (`risk_at_first_sight(2).ipynb`) implementing a leakage-aware credit-scoring pipeline on LendingClub accepted-loan data, comparing six classification models for origination screening and estimating contract-term and interest-rate effects via Double Machine Learning (DML).

## Overview

The workflow progresses from raw loan records to held-out operational screening and causal extensions:

1. **Data Provenance & Cohort Construction** — Loads the LendingClub accepted-loan archive (`2,260,701` rows, `151` columns), derives `issue_year` and harmonized completion/default statuses, inspects annual volume and right-censoring, and isolates the completed 2012–2015 individual-loan cohort (`N = 786,818`).
2. **Stratified Sampling & Leakage-Aware Feature Design** — Draws a stratified working sample (`119,999` loans, `18.64%` default prevalence) within `issue_year` and `default` strata. Removes identifiers, free-text fields, `zip_code`, and post-origination servicing/recovery/hardship/settlement variables. Engineers `fico_avg`, lumps `purpose` categories below `2%` into `other`, and drops predictors with `> 40%` missingness or near-zero variance, leaving `28` origination predictors.
3. **Exploratory Analysis & Audit Trail** — Generates a seven-step data-preparation audit table, default-rate curves by credit grade, loan term, and interest rate, and a grade-by-FICO-by-term risk heatmap.
4. **Leakage-Free Preprocessing** — Performs a stratified 70%/30% train/test split (`83,999` train / `36,000` test, `94` one-hot encoded features). Fits numeric median imputation and categorical level alignment (`Unknown` fallback) strictly on the training set.
5. **Six-Model Comparison & Operational Screening** — Evaluates Logit, Elastic-Net Logistic Regression (5-fold CV over `alpha` in `{0, 0.25, 0.5, 0.75, 1}`), CART (5-fold CV cost-complexity pruning with stump safeguard), Custom Bagging (`B = 80` with OOB tracking), scikit-learn `BaggingClassifier` (`B = 80`), and Random Forest (`300` trees) using ROC-AUC, Brier score, confusion-matrix metrics, cumulative gains, and lift.
6. **Double Machine Learning (DML) Extensions** — Runs 5-fold cross-fitted partially linear DML with elastic-net logistic nuisance models on the training sample for two binary treatments: 60-month vs. 36-month term (`term_60`) and high interest rate (`int_rate >= 15.99%`, the training 75th percentile).

## Requirements

- Python 3.x (tested on Python 3.12)
- Libraries:
  - `numpy`
  - `pandas`
  - `scipy`
  - `scikit-learn`
  - `statsmodels`
  - `matplotlib`
  - `seaborn`

Install dependencies directly or via the first code cell in the notebook:

```bash
pip install numpy pandas scipy scikit-learn statsmodels matplotlib seaborn
```

## Getting Started

1. **Download the Dataset**
   Obtain the LendingClub accepted-loans CSV (`accepted_2007_to_2018Q4.csv`, `accepted_2007-2018.csv`, or `.csv.gz`) from Kaggle (`wordsforthewise/lending-club`).

2. **Configure `DATA_DIR`**
   In Section 1 (Cell 5) of `risk_at_first_sight(2).ipynb`, update `DATA_DIR` to point to the folder containing your downloaded CSV:

   ```python
   DATA_DIR = Path(r"/path/to/your/lending_club_data")
   ```

   The loader automatically searches for common LendingClub filenames and nested Kaggle subdirectories.

3. **Run the Notebook**
   Execute all cells sequentially from top to bottom. Outputs, figures, and tables are displayed inline and saved under `results/`.

## Key Results

### Held-Out Test Performance (36,000 Loans)

| Model | Error | Accuracy | ROC-AUC | Brier Score | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logit | 0.1845 | 0.8155 | 0.7217 | 0.1362 | 456 | 390 | 28,901 | 6,253 |
| Elastic net | 0.1843 | 0.8158 | 0.7215 | 0.1363 | 457 | 381 | 28,910 | 6,252 |
| Random forest | 0.1846 | 0.8154 | 0.7200 | 0.1368 | 127 | 63 | 29,228 | 6,582 |
| Bagging (sklearn) | 0.1840 | 0.8160 | 0.7192 | 0.1366 | 466 | 382 | 28,909 | 6,243 |
| CART | 0.1851 | 0.8149 | 0.7048 | 0.1388 | 376 | 332 | 28,959 | 6,333 |
| Bagging (custom) | 0.1850 | 0.8150 | 0.7032 | 0.1390 | 195 | 146 | 29,145 | 6,514 |

### Double Machine Learning (Naive vs. Cross-Fitted DML)

| Treatment | Estimator | Effect (pp) [95% CI] |
| :--- | :--- | :---: |
| 60-month term (vs 36-month) | Naive diff-in-means | 19.05 [18.36, 19.74] |
| 60-month term (vs 36-month) | DML (elastic net, K-fold) | 62.49 [-5.29, 130.27] |
| High interest (>= 75th pct) | Naive diff-in-means | 18.63 [17.94, 19.32] |
| High interest (>= 75th pct) | DML (elastic net, K-fold) | -2.09 [-5.58, 1.39] |

## Reproducibility

A master seed (`BASE_SEED = 1363`) governs every stochastic step:

- `BASE_SEED + 1`: Stratified cohort sampling (`119,999` loans)
- `BASE_SEED + 3`: 70%/30% stratified train/test split
- `BASE_SEED + 4`: 5-fold CV splits for elastic-net logistic regression
- `BASE_SEED + 5`: CART training and 5-fold CV cost-complexity pruning
- `BASE_SEED + 9` to `BASE_SEED + 12`: 5-fold CV nuisance tuning and cross-fitting for the DML extensions
