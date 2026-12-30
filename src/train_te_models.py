"""Train the target-encoded models (LR, LR-margin XGBoost, LightGBM) with 5-fold CV.
Run from the project root: uv run python src/train_te_models.py  (about 1 hour)
Saves OOF and test predictions to artifacts/ for notebooks/03_blend.ipynb."""
import sys, time, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from features import build_frame, target_encode, logit

ART = Path("artifacts")
train = pd.read_csv("data/train.csv"); test = pd.read_csv("data/test.csv")
y = (train.pop("attrition") == "Yes").astype(int).values
X = train.drop(columns="id"); Xt = test.drop(columns="id")[X.columns]
CAT = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or X[c].dtype == bool]
NUM = [c for c in X.columns if c not in CAT]
feat, keys = build_frame(X, Xt, CAT, NUM)
onehot = pd.get_dummies(pd.concat([X, Xt], ignore_index=True)[CAT].astype(str), dtype=np.float32).values
cats = pd.concat([X, Xt], ignore_index=True)[CAT].astype(str).astype("category")
n = len(X); test_idx = np.arange(n, n + len(Xt))
print("features", feat.shape, "te keys", keys.shape[1], flush=True)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))

oof = {k: np.zeros(n) for k in ["te_lr", "te_xgb_margin", "te_lgb"]}
tst = {k: np.zeros(len(Xt)) for k in oof}
for k, (tr, va) in enumerate(folds):
    t0 = time.time()
    te_tr, (te_va, te_te) = target_encode(keys, y, tr, [va, test_idx], smoothing=20, seed=k)
    # --- logistic regression on logit(TE) + one-hot + raw numeric
    def lr_mat(idx, te):
        return np.hstack([logit(te), onehot[idx], feat[NUM].values[idx]])
    sc = StandardScaler().fit(lr_mat(tr, te_tr))
    A_tr, A_va, A_te = (sc.transform(lr_mat(i, t)) for i, t in [(tr, te_tr), (va, te_va), (test_idx, te_te)])
    lr = LogisticRegression(C=0.3, max_iter=3000).fit(A_tr, y[tr])
    m_tr, m_va, m_te = lr.decision_function(A_tr), lr.decision_function(A_va), lr.decision_function(A_te)
    oof["te_lr"][va] = m_va; tst["te_lr"] += m_te / 5
    # --- tree features: engineered + categoricals + TE
    def tree_df(idx, te):
        d = feat.iloc[idx].reset_index(drop=True)
        d = pd.concat([d, cats.iloc[idx].reset_index(drop=True),
                       pd.DataFrame(te, columns=[f"te_{c}" for c in keys.columns])], axis=1)
        return d
    T_tr, T_va, T_te = tree_df(tr, te_tr), tree_df(va, te_va), tree_df(test_idx, te_te)
    # --- XGBoost starting from the LR margins
    dtr = xgb.DMatrix(T_tr, label=y[tr], base_margin=m_tr, enable_categorical=True)
    dva = xgb.DMatrix(T_va, label=y[va], base_margin=m_va, enable_categorical=True)
    dte = xgb.DMatrix(T_te, base_margin=m_te, enable_categorical=True)
    params = dict(objective="binary:logistic", eval_metric="auc", max_depth=3, eta=0.03, subsample=0.8,
                  colsample_bytree=0.5, min_child_weight=50, reg_lambda=5, tree_method="hist", max_cat_to_onehot=1, nthread=-1, seed=42)
    bst = xgb.train(params, dtr, 6000, evals=[(dva, "va")], early_stopping_rounds=300, verbose_eval=False)
    rng = (0, bst.best_iteration + 1)
    oof["te_xgb_margin"][va] = bst.predict(dva, iteration_range=rng); tst["te_xgb_margin"] += bst.predict(dte, iteration_range=rng) / 5
    # --- LightGBM on the same features (no margin)
    m = lgb.LGBMClassifier(n_estimators=10000, learning_rate=0.02, num_leaves=31, min_child_samples=200, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.4, reg_lambda=5, verbose=-1, random_state=42)
    m.fit(T_tr, y[tr], eval_set=[(T_va, y[va])], eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
    oof["te_lgb"][va] = m.predict_proba(T_va)[:, 1]; tst["te_lgb"] += m.predict_proba(T_te)[:, 1] / 5
    print(f"fold {k}: " + "  ".join(f"{kk}={roc_auc_score(y[va], oof[kk][va]):.5f}" for kk in oof) + f"  xgb_iters={bst.best_iteration}  {time.time()-t0:.0f}s", flush=True)

for kk in oof:
    print(kk, "OOF", round(roc_auc_score(y, oof[kk]), 5)); np.save(ART / f"oof_{kk}.npy", oof[kk]); np.save(ART / f"test_{kk}.npy", tst[kk])
