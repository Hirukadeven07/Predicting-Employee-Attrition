# Predicting Employee Attrition

My solution to the Kaggle competition **[Playground Series S6E12: Predicting Employee Attrition](https://www.kaggle.com/competitions/playground-series-s6e12)**.

The task is to predict the probability that an employee leaves the company. Submissions are scored on **ROC AUC**.

## Results

5-fold stratified cross-validation (out-of-fold ROC AUC):

| Model | CV AUC | Blend weight |
|---|---|---|
| Logistic regression | 0.83105 | 0.00 |
| LightGBM | 0.83600 | 0.33 |
| XGBoost | 0.83595 | 0.29 |
| CatBoost | 0.83580 | 0.38 |
| **Rank-weighted blend** | **0.83624** | |

Final submission: `submissions/submission.csv`

## Project structure

```
├── data/                    # competition CSVs (not in git; download from Kaggle)
├── notebooks/
│   ├── 01_eda.ipynb         # exploratory data analysis
│   └── 02_modeling.ipynb    # 5-fold CV, 4 models, blend, submission
├── submissions/
│   └── submission.csv       # final blended submission
├── artifacts/               # out-of-fold / test predictions (not in git)
├── pyproject.toml           # dependencies
├── uv.lock                  # exact pinned versions
└── .python-version          # Python 3.12
```

## Approach

1. **EDA:** there are no missing values, and 18% of employees leave. `burnout_score` (high) and `engagement_score` (low) are by far the strongest signals. Adversarial validation gives AUC ≈ 0.50, so train and test come from the same distribution and CV can be trusted.
2. **Models:** logistic regression, LightGBM, XGBoost and CatBoost, each trained with 5-fold stratified CV and early stopping.
3. **Blend:** each model's predictions are turned into ranks, and the weighted average uses weights fitted on the out-of-fold predictions.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage its own isolated Python environment.

```bash
# one-time tools (macOS)
brew install uv libomp

# create .venv with every pinned package
uv sync

# register the Jupyter kernel
uv run python -m ipykernel install --user --name predicting-employee-attrition --display-name "Python (employee-attrition)"
```

Download the data from the competition's [Data tab](https://www.kaggle.com/competitions/playground-series-s6e12/data) into `data/`, then:

```bash
uv run jupyter lab
```

Run `notebooks/01_eda.ipynb`, then `notebooks/02_modeling.ipynb`. The second notebook writes `submissions/submission.csv`.
