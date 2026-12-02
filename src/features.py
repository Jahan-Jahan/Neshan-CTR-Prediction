"""Feature engineering. Every history-based feature uses only rows that happened BEFORE the current one."""
import json
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import HOLIDAYS, SMOOTH_M
from .data import haversine_km

_FA_TRANS = str.maketrans({"ي": "ی", "ك": "ک", "\u200c": " "})


def normalize_fa(text) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().translate(_FA_TRANS)
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_series(s: pd.Series) -> pd.Series:
    uniq = s.unique()
    return s.map(dict(zip(uniq, map(normalize_fa, uniq))))


# ---------------------------------------------------------------- opening hours
def build_open_lookup(points: pd.DataFrame):
    """int8 array [n_points, 7, 1440]: 1 open, 0 closed, -1 unknown (no work_hours).

    work_hours keys '1'..'7' are Saturday..Friday (verified from the data: key 7 is closed for 46% of
    points, key 6 has the shortest hours), NOT Monday..Sunday.
    """
    mask = np.full((len(points), 7, 1440), -1, dtype=np.int8)
    for row, wh in enumerate(points["work_hours"].to_numpy()):
        if not isinstance(wh, str) or not wh.strip():
            continue
        d = json.loads(wh)
        mask[row] = 0
        for k in range(7):
            for sh, sm, eh, em in d.get(str(k + 1), []):
                start, end = sh * 60 + sm, eh * 60 + em
                if end >= start:
                    mask[row, k, start:end + 1] = 1
                else:                       # overnight: spills into the next day
                    mask[row, k, start:] = 1
                    mask[row, (k + 1) % 7, :end + 1] = 1
    return mask, {pid: i for i, pid in enumerate(points["point_id"])}


def add_open_features(df, points):
    mask, pid2row = build_open_lookup(points)
    rows = df["point_id"].map(pid2row).to_numpy()
    mod = (df["hour"] * 60 + df["minute"]).to_numpy()
    dow = df["dayofweek"].to_numpy()
    key_fixed = (dow - 5) % 7        # Mon=0 -> key idx 2 ('3'), Sat=5 -> 0 ('1'), Fri=4 -> 6 ('7')
    key_legacy = dow                 # original notebook: key = dayofweek + 1 (assumes '1' = Monday)
    df["is_open"] = mask[rows, key_fixed, mod]
    df["is_open_legacy"] = mask[rows, key_legacy, mod]


# ---------------------------------------------------------------- text relevance
def add_text_features(df, points):
    t, n = df["term_norm"], df["name_norm"]
    df["term_len"] = t.str.len()
    df["name_len"] = n.str.len()
    df["exact_match"] = (t == n).astype(np.int8)
    # substring / token overlap on unique (term, name) pairs only: far fewer than 609k rows
    pairs = df[["term_norm", "name_norm"]].drop_duplicates()
    tt, nn = pairs["term_norm"].tolist(), pairs["name_norm"].tolist()
    sub, rec, jac = [], [], []
    for a, b in zip(tt, nn):
        sub.append(int(bool(a and b and (a in b or b in a))))
        sa, sb = set(a.split()), set(b.split())
        inter = len(sa & sb)
        rec.append(inter / len(sa) if sa else 0.0)
        jac.append(inter / len(sa | sb) if (sa | sb) else 0.0)
    pairs = pairs.assign(substring_match=sub, token_recall=rec, token_jaccard=jac)
    df[["substring_match", "token_recall", "token_jaccard"]] = df[["term_norm", "name_norm"]].merge(
        pairs, on=["term_norm", "name_norm"], how="left")[["substring_match", "token_recall", "token_jaccard"]].to_numpy()


def add_tfidf_similarity(df, points, chunk=100_000):
    """Cosine similarity between the query and the point name on char 2-4 grams (robust to Persian typos)."""
    names = points["name"].map(normalize_fa)
    uniq_terms, inv = np.unique(df["term_norm"].to_numpy(), return_inverse=True)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True, dtype=np.float32)
    vec.fit(np.concatenate([uniq_terms, names.to_numpy()]))
    T = vec.transform(uniq_terms).tocsr()
    N = vec.transform(names).tocsr()
    pid2row = {pid: i for i, pid in enumerate(points["point_id"])}
    prow = df["point_id"].map(pid2row).to_numpy()
    sim = np.zeros(len(df), dtype=np.float32)
    for s in range(0, len(df), chunk):
        e = min(s + chunk, len(df))
        sim[s:e] = np.asarray(T[inv[s:e]].multiply(N[prow[s:e]]).sum(axis=1)).ravel()
    df["tfidf_cos"] = sim
    return vec


# ---------------------------------------------------------------- past-only target statistics
def add_past_only_stats(frame, group_cols, prefix, prior, smooth_m):
    """Requires `frame` sorted by time. Counts/clicks BEFORE the current row, Bayesian-smoothed CTR."""
    g = frame.groupby(group_cols, observed=True, sort=False)
    past_imp = g.cumcount().astype(np.float32)
    past_clk = (g["clicked"].cumsum() - frame["clicked"]).astype(np.float32)
    frame[f"{prefix}_past_imp"] = past_imp
    frame[f"{prefix}_past_clk"] = past_clk
    frame[f"{prefix}_smooth_ctr"] = ((past_clk + smooth_m * prior) / (past_imp + smooth_m)).astype(np.float32)


def build_features(df: pd.DataFrame, points: pd.DataFrame, prior_ctr: float, artifacts: dict | None = None) -> pd.DataFrame:
    """`prior_ctr` must be computed on the training period only.

    If `artifacts` is a dict it receives objects needed at serving time (the fitted TF-IDF vectorizer)."""
    df["hour"], df["minute"], df["dayofweek"] = df["time"].dt.hour, df["time"].dt.minute, df["time"].dt.dayofweek
    df["date"] = df["time"].dt.strftime("%Y-%m-%d")
    df["is_weekend_ir"] = df["dayofweek"].isin([3, 4]).astype(np.int8)     # Thu/Fri
    df["is_holiday"] = df["date"].isin(HOLIDAYS).astype(np.int8)
    df["dist_km"] = haversine_km(df["search_lat"], df["search_lon"], df["point_lat"], df["point_lon"])
    df["log_dist_km"] = np.log1p(df["dist_km"])
    df["term_norm"] = normalize_series(df["term"])
    df["name_norm"] = normalize_series(df["name"])
    df["category_num"] = df["category"].astype(int)
    df["has_work_hours"] = df["work_hours"].notna().astype(np.int8)
    for c in ("number_of_comments", "avg_score"):
        df[c] = df[c].fillna(0.0)

    add_open_features(df, points)
    add_text_features(df, points)
    vec = add_tfidf_similarity(df, points)
    if artifacts is not None:
        artifacts["tfidf"] = vec

    df["cat_term"] = df["category_num"].astype(str) + "|" + df["term_norm"]
    df["pt_term"] = df["point_id"].astype(str) + "|" + df["term_norm"]
    add_past_only_stats(df, ["point_id"], "pt", prior_ctr, SMOOTH_M["pt"])
    add_past_only_stats(df, ["category_num"], "cat", prior_ctr, SMOOTH_M["cat"])
    add_past_only_stats(df, ["term_norm"], "term", prior_ctr, SMOOTH_M["term"])
    add_past_only_stats(df, ["pt_term"], "pt_term", prior_ctr, SMOOTH_M["pt_term"])
    add_past_only_stats(df, ["cat_term"], "cat_term", prior_ctr, SMOOTH_M["cat_term"])

    cum = df["clicked"].cumsum() - df["clicked"]
    n_before = np.arange(len(df), dtype=np.float32)
    df["global_past_ctr"] = np.where(n_before > 0, cum / np.maximum(n_before, 1), prior_ctr).astype(np.float32)
    return df


# ---------------------------------------------------------------- feature groups used by the experiments
BASE = ["hour", "dayofweek", "is_weekend_ir", "search_lon", "search_lat", "point_lon", "point_lat",
        "dist_km", "log_dist_km", "term_len", "name_len", "number_of_comments", "avg_score",
        "has_work_hours", "category_num"]
TEXT_LEGACY = ["exact_match", "substring_match", "token_recall", "token_jaccard"]
TEXT_NEW = ["tfidf_cos"]
HIST = [f"{p}_{s}" for p in ("pt", "cat", "term", "pt_term") for s in ("past_imp", "past_clk", "smooth_ctr")] + ["global_past_ctr"]
HIST_NEW = [f"cat_term_{s}" for s in ("past_imp", "past_clk", "smooth_ctr")]
STATIC_POINT_STATS = ["ctr", "impression"]   # columns of points.csv with unknown time window -> ablated
