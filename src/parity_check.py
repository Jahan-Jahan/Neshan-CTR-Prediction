"""Training/serving parity: the online code must reproduce the batch features and predictions.

1. Replay the last N impressions one by one: state is built from everything before them, features come from
   `Featurizer.compute`, then the label is fed back (exactly what the service does). Compare with the batch features
   and with the batch model output.
2. Check that the online rolling-scale logic equals the vectorised one used in the offline evaluation.

Run from the repo root (after `python -m src.train_final`):  python -m src.parity_check --n 3000
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd

from . import features as F
from .config import ARTIFACTS_DIR
from .data import load_raw
from .models import load_model
from .online import Featurizer, OnlineState, make_frame
from .robustness import hourly_scale_vector

RAW = ["term", "search_lat", "search_lon", "point_id", "time", "clicked", "category_num", "term_norm"]


def check_features(n, art):
    meta = json.loads((art / "meta.json").read_text())
    cols = meta["columns"]
    df, points = load_raw()
    df = F.build_features(df, points, meta["prior"])
    tail = df.iloc[-n:][RAW + [c for c in cols if c not in RAW]].copy()
    hist = df.iloc[:-n][["point_id", "category_num", "term_norm", "clicked"]].copy()
    del df

    state = OnlineState.from_history(hist["point_id"], hist["category_num"], hist["term_norm"], hist["clicked"])
    feat = Featurizer(pd.read_csv(art / "points.csv", float_precision="round_trip"), joblib.load(art / "tfidf.joblib"), meta["prior"])
    predict = load_model(art, meta["model"])

    online = []
    for r in tail.itertuples(index=False):
        f = feat.compute(state, r.term, r.point_id, r.search_lat, r.search_lon, r.time)
        online.append(f)
        state.update(int(r.point_id), int(r.category_num), r.term_norm, int(r.clicked))
    on_model = make_frame(online, cols, meta.get("dtypes"))            # exactly what the service feeds the model
    on = on_model.astype(float).reset_index(drop=True)
    ba = tail[cols].astype(float).reset_index(drop=True)

    rows = []
    for c in cols:
        d = (on[c] - ba[c]).abs()
        rows.append({"feature": c, "max_abs_diff": d.max(), "mismatches(>1e-4)": int((d > 1e-4).sum())})
    rep = pd.DataFrame(rows).sort_values("max_abs_diff", ascending=False)
    p_on, p_ba = predict(on_model), predict(tail[cols].reset_index(drop=True))
    return rep, float(np.abs(p_on - p_ba).max()), float(np.abs(p_on - p_ba).mean())


def check_rolling_scale(seed=0):
    rng = np.random.default_rng(seed)
    n_h = 24 * 6
    hour = np.sort(rng.integers(0, n_h, 20_000))
    hour[:n_h] = np.arange(n_h)                      # every hour populated
    hour = np.sort(hour)
    y = rng.binomial(1, 0.07, len(hour)).astype(float)
    p = np.clip(rng.normal(0.07, 0.03, len(hour)), 0.001, 0.9)
    offline = hourly_scale_vector(hour, y, p, 24)

    state, worst = OnlineState(), 0.0
    for h in range(n_h):
        worst = max(worst, abs(state.rolling_scale(h, 24) - offline[h]))
        for yy, pp in zip(y[hour == h], p[hour == h]):
            state.update(1, 1, "x", int(yy), h, float(pp))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    n = ap.parse_args().n
    art = ARTIFACTS_DIR / "serving"
    rep, pmax, pmean = check_features(n, art)
    pd.set_option("display.width", 200)
    print(f"=== feature parity on the last {n} impressions (worst 10 features) ===\n", rep.head(10).to_string(index=False))
    print(f"\nprediction difference online vs batch: max={pmax:.2e} mean={pmean:.2e}")
    worst = check_rolling_scale()
    print(f"rolling-scale difference online vs offline: max={worst:.2e}")
    ok = (rep["max_abs_diff"].max() < 1e-4) and pmax < 1e-4 and worst < 1e-9
    print("PARITY OK" if ok else "PARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
