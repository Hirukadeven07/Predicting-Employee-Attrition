# Predicting Employee Attrition

Kaggle Playground Series S6E12: https://www.kaggle.com/competitions/playground-series-s6e12

Predict the probability that an employee leaves. Metric is ROC AUC.

Blend of logistic regression, LightGBM, XGBoost and CatBoost, plus a second set of models
on target-encoded features (XGBoost started from logistic regression margins). 5-fold CV.
CV AUC 0.8368.

## Setup

```
brew install uv libomp
uv sync
uv run jupyter lab
```

Put the competition csv files in `data/`, then run the notebooks in order.
`src/train_te_models.py` has to run before `03_blend.ipynb` (takes about an hour).
