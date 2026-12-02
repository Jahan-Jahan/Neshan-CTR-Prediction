"""Serving-time scoring that mirrors the batch pipeline.

* `OnlineState`  - live counters (the "feature store"): impressions/clicks per point, category, query, point x query,
                   category x query, plus hourly (clicks, predictions) bins for rolling recalibration.
* `Featurizer`   - computes exactly the features of `src/features.py` for ONE request from the state.
* `Scorer`       - featurizer + model + rolling rescaling + pending-impression bookkeeping.

Training/serving parity is checked by `python -m src.parity_check`.
"""
import json
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import features as F
from .config import HOLIDAYS, SMOOTH_M
from .data import haversine_km
from .models import load_model

EPS = 1e-6
f32 = np.float32
GROUPS = ("pt", "cat", "term", "pt_term", "cat_term")
HOUR = pd.Timedelta(hours=1)


def _keys(point_id, category, term_norm) -> dict:
    return {"pt": point_id, "cat": category, "term": term_norm,
            "pt_term": (point_id, term_norm), "cat_term": (category, term_norm)}


# ---------------------------------------------------------------- state
class OnlineState:
    def __init__(self):
        self.counts = {g: {} for g in GROUPS}      # key -> [impressions, clicks]
        self.n = 0
        self.clicks = 0
        self.hours = {}                            # hour index -> [sum_clicks, sum_raw_pred, n]

    def update(self, point_id, category, term_norm, clicked, hour_idx=None, raw_p=None):
        for g, k in _keys(point_id, category, term_norm).items():
            c = self.counts[g].get(k)
            if c is None:
                self.counts[g][k] = [1, clicked]
            else:
                c[0] += 1
                c[1] += clicked
        self.n += 1
        self.clicks += clicked
        if hour_idx is not None:
            b = self.hours.setdefault(hour_idx, [0.0, 0.0, 0])
            b[0] += clicked
            b[1] += raw_p
            b[2] += 1

    def rolling_scale(self, hour_idx, window_h=24, lo=0.5, hi=2.0) -> float:
        """Observed CTR / mean raw prediction over the `window_h` hours BEFORE `hour_idx` (1.0 if no data)."""
        sy = sp = 0.0
        n = 0
        for h in range(max(0, hour_idx - window_h), hour_idx):
            b = self.hours.get(h)
            if b:
                sy, sp, n = sy + b[0], sp + b[1], n + b[2]
        if n == 0:
            return 1.0
        return float(np.clip(sy / max(sp, EPS), lo, hi))

    @classmethod
    def from_history(cls, point_id, category, term_norm, clicked):
        st = cls()
        for a, b, c, d in zip(point_id, category, term_norm, clicked):
            st.update(int(a), int(b), c, int(d))
        return st

    def save(self, path):
        joblib.dump({"counts": self.counts, "n": self.n, "clicks": self.clicks, "hours": self.hours}, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        st = cls()
        st.counts, st.n, st.clicks, st.hours = d["counts"], d["n"], d["clicks"], d["hours"]
        return st


# ---------------------------------------------------------------- features
class Featurizer:
    def __init__(self, points: pd.DataFrame, tfidf_vec, prior: float):
        self.points = points.reset_index(drop=True)
        self.prior = prior
        self.vec = tfidf_vec
        self.pid2row = {int(p): i for i, p in enumerate(self.points["point_id"])}
        self.name_norm = [F.normalize_fa(x) for x in self.points["name"]]
        self.N = tfidf_vec.transform(self.name_norm).tocsr()
        self.open_mask, _ = F.build_open_lookup(self.points)
        self.lon = self.points["point_lon"].to_numpy(float)
        self.lat = self.points["point_lat"].to_numpy(float)
        self.category = self.points["category"].astype(int).to_numpy()
        self.comments = self.points["number_of_comments"].fillna(0.0).to_numpy(float)
        self.score = self.points["avg_score"].fillna(0.0).to_numpy(float)
        self.has_hours = self.points["work_hours"].notna().astype(int).to_numpy()

    def known(self, point_id) -> bool:
        return int(point_id) in self.pid2row

    def compute(self, state: OnlineState, query, point_id, lat, lon, ts: pd.Timestamp) -> dict:
        row = self.pid2row[int(point_id)]
        t, nm = F.normalize_fa(query), self.name_norm[row]
        cat = int(self.category[row])
        hour, minute, dow = ts.hour, ts.minute, ts.dayofweek

        f = {"hour": hour, "dayofweek": dow, "is_weekend_ir": int(dow in (3, 4)),
             "is_holiday": int(ts.strftime("%Y-%m-%d") in HOLIDAYS),
             "search_lon": lon, "search_lat": lat, "point_lon": self.lon[row], "point_lat": self.lat[row],
             "number_of_comments": self.comments[row], "avg_score": self.score[row],
             "has_work_hours": self.has_hours[row], "category_num": cat,
             "term_len": len(t), "name_len": len(nm)}
        dist = float(haversine_km(lat, lon, self.lat[row], self.lon[row]))
        f["dist_km"], f["log_dist_km"] = dist, float(np.log1p(dist))
        f["is_open"] = int(self.open_mask[row, (dow - 5) % 7, hour * 60 + minute])

        sa, sb = set(t.split()), set(nm.split())
        inter = len(sa & sb)
        f["exact_match"] = int(t == nm)
        f["substring_match"] = int(bool(t and nm and (t in nm or nm in t)))
        f["token_recall"] = inter / len(sa) if sa else 0.0
        f["token_jaccard"] = inter / len(sa | sb) if (sa | sb) else 0.0
        f["tfidf_cos"] = np.asarray(self.vec.transform([t]).multiply(self.N[row]).sum(axis=1), dtype=np.float32).ravel()[0]   # same op as batch

        for g, key in _keys(int(point_id), cat, t).items():
            imp, clk = state.counts[g].get(key, (0, 0))
            m = SMOOTH_M[g]
            f[f"{g}_past_imp"], f[f"{g}_past_clk"] = imp, clk
            # batch computes this in float32 (float32 counts + python scalars); mirror it so that values sitting on a
            # tree split threshold land on the same side online and offline
            f[f"{g}_smooth_ctr"] = (f32(clk) + f32(m * self.prior)) / (f32(imp) + f32(m))
        f["global_past_ctr"] = f32(state.clicks / state.n) if state.n > 0 else f32(self.prior)
        return f


def make_frame(features: list, columns: list, dtypes: dict | None) -> pd.DataFrame:
    """Rows of feature dicts -> model input with the column order AND dtypes used in training."""
    X = pd.DataFrame(features)[columns]
    return X.astype(dtypes) if dtypes else X


# ---------------------------------------------------------------- scorer
class Scorer:
    def __init__(self, predict, meta: dict, featurizer: Featurizer, state: OnlineState, pending_cap=200_000):
        self.predict_fn, self.meta, self.feat, self.state = predict, meta, featurizer, state
        self.columns = meta["columns"]
        self.anchor = pd.Timestamp(meta["anchor"])
        self.window_h = meta.get("rolling_window_h", 24)
        self.pending: OrderedDict = OrderedDict()
        self.pending_cap = pending_cap
        self.lock = threading.Lock()

    @classmethod
    def load(cls, art_dir, resume=True):
        art = Path(art_dir)
        meta = json.loads((art / "meta.json").read_text())
        predict = load_model(art, meta["model"])
        feat = Featurizer(pd.read_csv(art / "points.csv", float_precision="round_trip"), joblib.load(art / "tfidf.joblib"), meta["prior"])
        live = art / "state_live.joblib"
        state = OnlineState.load(live if (resume and live.exists()) else art / "state.joblib")
        return cls(predict, meta, feat, state)

    def hour_index(self, ts: pd.Timestamp) -> int:
        return int(np.floor((ts - self.anchor) / HOUR))

    def features(self, query, point_id, lat, lon, ts) -> dict:
        with self.lock:
            return self.feat.compute(self.state, query, point_id, lat, lon, ts)

    def predict(self, query, point_id, lat, lon, ts, search_id=None) -> dict:
        search_id = search_id or uuid.uuid4().hex
        with self.lock:
            if search_id in self.pending:
                raise KeyError(f"search_id {search_id} already has a pending impression")
            f = self.feat.compute(self.state, query, point_id, lat, lon, ts)
            h = self.hour_index(ts)
            scale = self.state.rolling_scale(h, self.window_h)
        X = make_frame([f], self.columns, self.meta.get("dtypes"))
        raw = float(self.predict_fn(X)[0])
        cal = float(np.clip(raw * scale, EPS, 1 - EPS))
        with self.lock:
            self.pending[search_id] = {"point_id": int(point_id), "category": f["category_num"], "term": F.normalize_fa(query),
                                       "hour": h, "raw": raw}
            while len(self.pending) > self.pending_cap:
                self.pending.popitem(last=False)
        return {"search_id": search_id, "ctr": cal, "ctr_raw": raw, "rolling_scale": scale,
                "model_version": self.meta["model_version"]}

    def feedback(self, search_id: str, clicked: bool) -> dict:
        with self.lock:
            p = self.pending.pop(search_id)           # KeyError if unknown / already consumed
            self.state.update(p["point_id"], p["category"], p["term"], int(clicked), p["hour"], p["raw"])
            return {"search_id": search_id, "history_size": self.state.n}

    def stats(self) -> dict:
        with self.lock:
            return {"history_size": self.state.n,
                    "global_ctr": self.state.clicks / self.state.n if self.state.n else None,
                    "pending_impressions": len(self.pending),
                    "model_version": self.meta["model_version"]}

    def save_state(self, path):
        with self.lock:
            self.state.save(path)
