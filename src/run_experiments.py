"""Baselines -> incremental model versions -> ablations, all evaluated on the same chronological test set.

Run from the repo root:  python -m src.run_experiments
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .config import REPORTS_DIR
from .evaluate import all_metrics
from .models import BACKEND, fit_gbm
from .pipeline import experiment_defs, prepare


def main():
    t0 = time.time()
    P = prepare()
    df, y, tr, va, te = P.df, P.y, P.tr, P.va, P.te
    print(f"features ready in {time.time() - t0:.0f}s | backend={BACKEND}", flush=True)
    print({k: (int(m.sum()), round(float(y[m].mean()), 4)) for k, m in (("train", tr), ("val", va), ("test", te))})

    rows, importances = [], {}
    rows.append({"experiment": "B0 constant train CTR", **all_metrics(y[te], np.full(te.sum(), P.prior)), "best_iter": 0})
    rows.append({"experiment": "B1 point smoothed past-CTR only", **all_metrics(y[te], df.loc[te, "pt_smooth_ctr"]), "best_iter": 0})
    lr_cols = ["log_dist_km", "pt_smooth_ctr", "cat_smooth_ctr", "term_smooth_ctr", "tfidf_cos", "token_recall", "substring_match", "is_open"]
    sc = StandardScaler().fit(df.loc[tr, lr_cols])
    lr = LogisticRegression(max_iter=500).fit(sc.transform(df.loc[tr, lr_cols]), y[tr])
    rows.append({"experiment": "B2 logistic regression (8 features)",
                 **all_metrics(y[te], lr.predict_proba(sc.transform(df.loc[te, lr_cols]))[:, 1]), "best_iter": 0})

    for name, (cols, cats) in experiment_defs().items():
        t1 = time.time()
        predict, best, imp = fit_gbm(df.loc[tr, cols], y[tr], df.loc[va, cols], y[va], cats)
        rows.append({"experiment": name, **all_metrics(y[te], predict(df.loc[te, cols])), "best_iter": best})
        importances[name] = imp.head(15).round(1).to_dict()
        print(f"{name}: AUC={rows[-1]['roc_auc']:.4f} LL={rows[-1]['logloss']:.5f} iter={best} ({time.time() - t1:.0f}s)", flush=True)

    res = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(exist_ok=True)
    res.to_csv(REPORTS_DIR / "experiments_test.csv", index=False)
    (REPORTS_DIR / "importance.json").write_text(json.dumps(importances, indent=1))
    pd.set_option("display.width", 220)
    print(res.round(4).to_string(index=False))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
