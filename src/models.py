"""GBM wrapper: LightGBM when installed, scikit-learn HistGradientBoosting as a fallback."""
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")   # cosmetic LightGBM warning

try:
    import lightgbm as lgb
    BACKEND = "lightgbm"
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    BACKEND = "sklearn-histgb"


def fit_gbm(Xtr, ytr, Xva, yva, cat_cols, seed=42, keep_model=False):
    """Returns (predict_fn, best_iteration, importance). Early stopping uses the VAL set only.

    With keep_model=True the returned predict_fn carries `.model` (and `.categories`) so it can be exported.
    """
    Xtr, Xva = Xtr.copy(), Xva.copy()
    if BACKEND == "lightgbm":
        for c in cat_cols:
            Xtr[c] = Xtr[c].astype("category")
            Xva[c] = pd.Categorical(Xva[c], categories=Xtr[c].cat.categories)
        m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=200,
                               colsample_bytree=0.8, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
                               random_state=seed, n_jobs=-1, verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])

        def predict(X):
            X = X.copy()
            for c in cat_cols:
                X[c] = pd.Categorical(X[c], categories=Xtr[c].cat.categories)
            return m.predict_proba(X)[:, 1]
        predict.model = m
        predict.categories = {c: Xtr[c].cat.categories.tolist() for c in cat_cols}
        imp = pd.Series(m.booster_.feature_importance("gain"), index=Xtr.columns)
        return predict, m.best_iteration_, imp.sort_values(ascending=False)

    params = dict(learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=5.0,
                  categorical_features=[c in cat_cols for c in Xtr.columns] or None, early_stopping=False, random_state=seed)
    m = HistGradientBoostingClassifier(max_iter=300, **params).fit(Xtr, ytr)
    best = int(np.argmin([log_loss(yva, p[:, 1]) for p in m.staged_predict_proba(Xva)])) + 1
    if keep_model:                       # refit truncated at the best iteration (deterministic: no subsampling)
        m = HistGradientBoostingClassifier(max_iter=best, **params).fit(Xtr, ytr)
        predict = lambda X: m.predict_proba(X)[:, 1]
        predict.model = m
        predict.categories = {}
        return predict, best, pd.Series(dtype=float)

    def predict(X):
        for i, p in enumerate(m.staged_predict_proba(X), 1):
            if i == best:
                return p[:, 1]
    return predict, best, pd.Series(dtype=float)


def export_model(predict, out_dir) -> dict:
    """Save a model fitted with keep_model=True; returns the metadata needed to load it again."""
    out = Path(out_dir)
    if BACKEND == "lightgbm":
        predict.model.booster_.save_model(str(out / "model.txt"))
        return {"backend": BACKEND, "file": "model.txt", "categories": predict.categories}
    joblib.dump(predict.model, out / "model.joblib")
    return {"backend": BACKEND, "file": "model.joblib", "categories": {}}


def load_model(out_dir, frag: dict):
    """Returns predict(X: DataFrame) -> probabilities. X must have the training columns in training order."""
    if frag["backend"] != BACKEND:
        raise RuntimeError(f"model was trained with {frag['backend']} but {BACKEND} is installed")
    path = Path(out_dir) / frag["file"]
    if BACKEND == "lightgbm":
        booster = lgb.Booster(model_file=str(path))
        cats = frag["categories"]

        def predict(X):
            X = X.copy()
            for c, cs in cats.items():
                X[c] = pd.Categorical(X[c], categories=cs)
            return booster.predict(X)
        return predict
    m = joblib.load(path)
    return lambda X: m.predict_proba(X)[:, 1]
