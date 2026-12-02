"""Train the final model and export everything the service needs to artifacts/serving/.

Run from the repo root:  python -m src.train_final
Artifacts: model file, meta.json, points.csv, tfidf.joblib, state.joblib (warm-started feature counters).
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd

from .config import ARTIFACTS_DIR, HOLIDAYS, SEED, SMOOTH_M
from .evaluate import all_metrics
from .models import BACKEND, export_model, fit_gbm, load_model
from .online import HOUR, OnlineState
from .pipeline import experiment_defs, pick, prepare

WARM_HOURS = 72          # hours of (prediction, label) history used to warm-start rolling recalibration


def main():
    t0 = time.time()
    out = ARTIFACTS_DIR / "serving"
    out.mkdir(parents=True, exist_ok=True)

    P = prepare()
    name, (cols, cats) = pick(experiment_defs(), "E4")
    print(f"training '{name}' with backend={BACKEND}", flush=True)
    predict, best, _ = fit_gbm(P.df.loc[P.tr, cols], P.y[P.tr], P.df.loc[P.va, cols], P.y[P.va], cats, seed=SEED, keep_model=True)
    test_metrics = all_metrics(P.y[P.te], predict(P.df.loc[P.te, cols]))
    print("test metrics (raw model):", {k: round(v, 4) for k, v in test_metrics.items()}, flush=True)

    frag = export_model(predict, out)
    reloaded = load_model(out, frag)
    sample = P.df.loc[P.te, cols].head(2000)
    assert np.allclose(reloaded(sample), predict(sample), atol=1e-9), "reloaded model differs from the trained one"

    # warm-start state: replay ALL history (train + val + test) so the service continues from the end of the data
    h = P.history
    state = OnlineState.from_history(h["point_id"], h["category_num"], h["term_norm"], h["clicked"])
    tail = h["time"] >= h["time"].max() - pd.Timedelta(hours=WARM_HOURS)
    p_tail = predict(P.df.loc[tail.to_numpy(), cols])
    hours = ((h.loc[tail, "time"] - P.val_start) / HOUR).to_numpy().astype(int)
    for hr, y, p in zip(hours, h.loc[tail, "clicked"].to_numpy(), p_tail):
        b = state.hours.setdefault(int(hr), [0.0, 0.0, 0])
        b[0] += int(y); b[1] += float(p); b[2] += 1
    state.save(out / "state.joblib")

    P.points.to_csv(out / "points.csv", index=False)
    joblib.dump(P.tfidf, out / "tfidf.joblib")
    meta = {"model_version": f"{BACKEND}-{pd.Timestamp.now().strftime('%Y%m%d')}-seed{SEED}", "model": frag,
            "columns": cols, "dtypes": {c: str(P.df[c].dtype) for c in cols}, "categorical": cats, "best_iteration": int(best), "prior": P.prior,
            "smooth_m": SMOOTH_M, "holidays": sorted(HOLIDAYS), "anchor": str(P.val_start),
            "data_end": str(h["time"].max()), "rolling_window_h": 24, "warm_hours": WARM_HOURS,
            "train_end": str(P.val_start), "test_metrics_raw": test_metrics}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    print(f"exported to {out} ({len(h):,} history rows, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
