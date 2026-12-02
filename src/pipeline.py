"""Shared data preparation: load -> chronological split -> features. Used by every experiment script."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import features as F
from .config import TEST_DAYS, VAL_DAYS
from .data import load_raw
from .models import BACKEND


@dataclass
class Prepared:
    df: pd.DataFrame
    y: np.ndarray
    tr: pd.Series
    va: pd.Series
    te: pd.Series
    prior: float
    val_start: pd.Timestamp
    test_start: pd.Timestamp
    points: pd.DataFrame | None = None       # raw points table (serving)
    history: pd.DataFrame | None = None      # time, point_id, category_num, term_norm, clicked (serving state)
    tfidf: object = None                     # fitted TF-IDF vectorizer (serving)


def prepare() -> Prepared:
    df, points = load_raw()
    t_max = df["time"].max()
    test_start = t_max - pd.Timedelta(days=TEST_DAYS)
    val_start = t_max - pd.Timedelta(days=TEST_DAYS + VAL_DAYS)
    prior = float(df.loc[df["time"] < val_start, "clicked"].mean())       # TRAIN-only prior
    artifacts = {}
    df = F.build_features(df, points, prior, artifacts)
    history = df[["time", "point_id", "category_num", "term_norm", "clicked"]].copy()

    keep = ["time", "clicked"] + list(dict.fromkeys(
        F.BASE + F.TEXT_LEGACY + F.TEXT_NEW + F.HIST + F.HIST_NEW + F.STATIC_POINT_STATS
        + ["is_open", "is_open_legacy", "is_holiday"]))
    if BACKEND == "lightgbm":
        df["term_norm_cat"] = df["term_norm"]
        keep.append("term_norm_cat")
    df = df[keep].copy()                                                   # drop raw strings: saves RAM

    tr = df["time"] < val_start
    va = (df["time"] >= val_start) & (df["time"] < test_start)
    te = df["time"] >= test_start
    return Prepared(df, df["clicked"].to_numpy(), tr, va, te, prior, val_start, test_start,
                    points=points, history=history, tfidf=artifacts["tfidf"])


def experiment_defs() -> dict:
    """name -> (columns, categorical columns). Incremental model versions and ablations."""
    clean = F.BASE + F.TEXT_LEGACY + F.HIST
    final = clean + ["is_open"] + F.TEXT_NEW + F.HIST_NEW + ["is_holiday"]
    exps = {
        "E2 gbm: legacy open-hours mapping": (clean + ["is_open_legacy"], ["category_num"]),
        "E3 gbm: + fixed open-hours mapping": (clean + ["is_open"], ["category_num"]),
        "E4 gbm: + tfidf + cat_term + holiday (FINAL)": (final, ["category_num"]),
        "E5 ablation: FINAL + points.ctr/impression": (final + F.STATIC_POINT_STATS, ["category_num"]),
    }
    if BACKEND == "lightgbm":   # native high-cardinality categorical support needed
        exps = {"E1 LEGACY: term_norm as categorical + ctr/impression":
                (clean + ["is_open_legacy", "term_norm_cat"] + F.STATIC_POINT_STATS, ["category_num", "term_norm_cat"]),
                **exps}
    return exps


def pick(exps: dict, prefix: str):
    return next((k, v) for k, v in exps.items() if k.startswith(prefix))
