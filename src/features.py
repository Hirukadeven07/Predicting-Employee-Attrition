"""Feature engineering for S6E12 (employee attrition).

Everything that uses the target (target encoding) is fitted inside each CV fold,
with an inner K-fold for the training rows, so out-of-fold scores stay honest.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

EDU_ORDER = {"High School": 0, "Bachelors": 1, "Masters": 2, "PhD": 3}
PAIRS = [
    ("overtime_hours_per_week", "department"),
    ("overtime_hours_per_week", "job_role"),
    ("manager_support_score", "engagement_score"),
    ("burnout_score", "engagement_score"),
    ("burnout_score", "overtime_hours_per_week"),
    ("job_role", "work_mode"),
    ("job_level", "job_role"),
    ("salary_hike_pct", "performance_rating"),
]


def build_frame(train: pd.DataFrame, test: pd.DataFrame, cat_cols, num_cols):
    """Return (all_df, te_keys): engineered features on train+test stacked, plus integer-coded
    keys for target encoding."""
    df = pd.concat([train, test], ignore_index=True)
    out = df[num_cols].astype(float).copy()
    out["education_ord"] = df["education_level"].map(EDU_ORDER).astype(float)

    # Digit features: the synthetic generator leaves structure in integer / decimal parts
    float_cols = [c for c in num_cols if (df[c] % 1 != 0).any()]
    for c in float_cols:
        out[f"{c}_int"] = np.floor(df[c])
        out[f"{c}_dec"] = np.round((df[c] - np.floor(df[c])) * 10)
    out["income_hundreds"] = df["monthly_income"] // 100
    out["income_thousands"] = df["monthly_income"] // 1000
    out["income_last2"] = df["monthly_income"] % 100
    out["income_last3"] = df["monthly_income"] % 1000

    # Integer-coded keys for target encoding: every column as a category, plus selected pairs
    keys = {}
    for c in list(num_cols) + list(cat_cols) + ["income_hundreds"]:
        src = out[c] if c in out else df[c]
        keys[c] = pd.factorize(src.astype(str))[0]
    for a, b in PAIRS:
        keys[f"{a}__{b}"] = pd.factorize(df[a].astype(str) + "|" + df[b].astype(str))[0]
    keys = pd.DataFrame(keys)

    # Frequency features (unsupervised, so computed on train+test together)
    for c in keys.columns:
        out[f"freq_{c}"] = np.log1p(keys[c].map(keys[c].value_counts()))
    return out, keys


def _te_fit_apply(codes_fit, y_fit, codes_apply, n_levels, prior, smoothing):
    s = np.bincount(codes_fit, weights=y_fit, minlength=n_levels)
    n = np.bincount(codes_fit, minlength=n_levels)
    enc = (s + prior * smoothing) / (n + smoothing)
    return enc[codes_apply]


def target_encode(keys: pd.DataFrame, y, tr_idx, apply_idx_list, smoothing=20, inner_folds=5, seed=0):
    """Target-encode every key column.

    Training rows (tr_idx) get inner out-of-fold encodings; each array in apply_idx_list
    (e.g. validation rows, test rows) gets encodings fitted on all of tr_idx.
    Returns (te_train, [te_apply, ...]) as float32 arrays.
    """
    K = keys.values
    n_levels = K.max(axis=0) + 1
    y_tr = y[tr_idx].astype(float)
    prior = y_tr.mean()
    te_tr = np.zeros((len(tr_idx), K.shape[1]), np.float32)
    inner = StratifiedKFold(inner_folds, shuffle=True, random_state=seed)
    for a, b in inner.split(tr_idx, y_tr):
        for j in range(K.shape[1]):
            te_tr[b, j] = _te_fit_apply(K[tr_idx[a], j], y_tr[a], K[tr_idx[b], j], n_levels[j], prior, smoothing)
    te_apply = []
    for idx in apply_idx_list:
        arr = np.zeros((len(idx), K.shape[1]), np.float32)
        for j in range(K.shape[1]):
            arr[:, j] = _te_fit_apply(K[tr_idx, j], y_tr, K[idx, j], n_levels[j], prior, smoothing)
        te_apply.append(arr)
    return te_tr, te_apply


def logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))
