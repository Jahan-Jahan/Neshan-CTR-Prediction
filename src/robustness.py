"""Step 1: is the improvement real? (several seeds + paired block bootstrap)
Step 2: can we fix calibration under temporal drift? (Platt / isotonic on val, rolling 24h rescaling)

Run from the repo root:  python -m src.robustness --seeds 3 --boot 300
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from .config import REPORTS_DIR, SEED
from .evaluate import all_metrics
from .models import BACKEND, fit_gbm
from .pipeline import experiment_defs, pick, prepare

EPS = 1e-6
logit = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))


# ------------------------------------------------------------------ step 1
def train_seeds(P, cols, cats, seeds):
    runs = []
    for s in seeds:
        predict, best, _ = fit_gbm(P.df.loc[P.tr, cols], P.y[P.tr], P.df.loc[P.va, cols], P.y[P.va], cats, seed=s)
        runs.append({"seed": s, "best_iter": best, "val": predict(P.df.loc[P.va, cols]), "test": predict(P.df.loc[P.te, cols])})
        print(f"  seed {s}: best_iter={best}", flush=True)
    return runs


def paired_block_bootstrap(y, p_new, p_old, blocks, n_boot, seed=SEED):
    """Resample whole hours (not single rows) so temporal correlation is respected. Positive delta = new is better."""
    rng = np.random.default_rng(seed)
    ids = pd.factorize(blocks)[0]
    groups = [np.where(ids == b)[0] for b in range(ids.max() + 1)]
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        yy, a, b = y[idx], p_new[idx], p_old[idx]
        out.append({"d_roc_auc": roc_auc_score(yy, a) - roc_auc_score(yy, b),
                    "d_pr_auc": average_precision_score(yy, a) - average_precision_score(yy, b),
                    "d_logloss_gain": log_loss(yy, b) - log_loss(yy, a)})
    d = pd.DataFrame(out)
    return pd.DataFrame({"mean": d.mean(), "ci2.5": d.quantile(0.025), "ci97.5": d.quantile(0.975), "share>0": (d > 0).mean()})


# ------------------------------------------------------------------ step 2
def hourly_scale_vector(hour, y, p, window_h=24, lo=0.5, hi=2.0):
    """Per-hour multiplier = observed CTR / mean prediction over the previous `window_h` hours (1.0 for hour 0)."""
    n_h = int(hour.max()) + 1
    sy, sp = np.bincount(hour, y, n_h), np.bincount(hour, p, n_h)
    cy, cp = np.concatenate([[0], np.cumsum(sy)]), np.concatenate([[0], np.cumsum(sp)])
    scale = np.ones(n_h)
    for h in range(1, n_h):
        a = max(0, h - window_h)
        scale[h] = np.clip((cy[h] - cy[a]) / max(cp[h] - cp[a], EPS), lo, hi)
    return scale


def rolling_scale(P, p_val, p_test, window_h=24, lo=0.5, hi=2.0):
    """Online recalibration: multiply predictions by (observed CTR / mean prediction) of the previous `window_h`
    hours. Uses only rows that happened before the current hour (assumes clicks are logged within an hour)."""
    t = pd.concat([P.df.loc[P.va, "time"], P.df.loc[P.te, "time"]]).to_numpy()
    y = np.concatenate([P.y[P.va], P.y[P.te]]).astype(float)
    p = np.concatenate([p_val, p_test])
    hour = ((t - np.datetime64(P.val_start)) / np.timedelta64(1, "h")).astype(int)
    scale = hourly_scale_vector(hour, y, p, window_h, lo, hi)
    return np.clip(p_test * scale[hour[len(p_val):]], EPS, 1 - EPS)


def calibration_table(P, p_val, p_test):
    y_va, y_te = P.y[P.va], P.y[P.te]
    platt = LogisticRegression(C=1e6, max_iter=500).fit(logit(p_val).reshape(-1, 1), y_va)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(p_val, y_va)
    variants = {
        "raw": p_test,
        "platt_on_val": platt.predict_proba(logit(p_test).reshape(-1, 1))[:, 1],
        "isotonic_on_val": iso.predict(p_test),
        "rolling_24h_scale": rolling_scale(P, p_val, p_test, 24),
        "rolling_72h_scale": rolling_scale(P, p_val, p_test, 72),
    }
    rows = [{"method": k, "mean_pred": float(v.mean()), "mean_true": float(y_te.mean()), **all_metrics(y_te, v)} for k, v in variants.items()]
    return pd.DataFrame(rows), variants


def reliability_plot(y, variants, path, n_bins=20):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for name in ("raw", "rolling_24h_scale"):
        p = variants[name]
        idx = np.array_split(np.argsort(p), n_bins)
        ax.plot([p[i].mean() for i in idx], [y[i].mean() for i in idx], marker="o", label=name)
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="perfect")
    ax.set_xlabel("mean predicted CTR (equal-count bins)"); ax.set_ylabel("observed CTR"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("Reliability on the test period")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--boot", type=int, default=300)
    args = ap.parse_args()
    t0 = time.time()
    P = prepare()
    exps = experiment_defs()
    new_name, (new_cols, new_cats) = pick(exps, "E4")
    old_name, (old_cols, old_cats) = pick(exps, "E1") if BACKEND == "lightgbm" else pick(exps, "E2")
    seeds = [SEED + i for i in range(args.seeds)]
    print(f"backend={BACKEND} | baseline='{old_name}' | final='{new_name}' | seeds={seeds}", flush=True)

    y_te = P.y[P.te]
    runs = {}
    for label, cols, cats in (("baseline", old_cols, old_cats), ("final", new_cols, new_cats)):
        print(f"training {label}:", flush=True)
        runs[label] = train_seeds(P, cols, cats, seeds)

    # ---- step 1a: per-seed metrics
    rows = []
    for label, rs in runs.items():
        for r in rs:
            rows.append({"model": label, "seed": r["seed"], "best_iter": r["best_iter"], **all_metrics(y_te, r["test"])})
    per_seed = pd.DataFrame(rows)
    keys = ["roc_auc", "pr_auc", "logloss", "lift@1%", "ece_q20"]
    summary = per_seed.groupby("model")[keys].agg(["mean", "std"]).round(4)

    # ---- step 1b: paired block bootstrap on the seed-averaged predictions
    ens = {l: (np.mean([r["val"] for r in rs], axis=0), np.mean([r["test"] for r in rs], axis=0)) for l, rs in runs.items()}
    hours = P.df.loc[P.te, "time"].dt.floor("h").to_numpy()
    boot = paired_block_bootstrap(y_te, ens["final"][1], ens["baseline"][1], hours, args.boot)

    # ---- step 2: calibration of the final (seed-averaged) model
    calib, variants = calibration_table(P, *ens["final"])

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "figures").mkdir(exist_ok=True)
    per_seed.to_csv(REPORTS_DIR / "robustness_per_seed.csv", index=False)
    boot.to_csv(REPORTS_DIR / "bootstrap_final_vs_baseline.csv")
    calib.to_csv(REPORTS_DIR / "calibration.csv", index=False)
    reliability_plot(y_te, variants, REPORTS_DIR / "figures" / "reliability.png")

    pd.set_option("display.width", 220)
    print("\n=== per-seed mean/std on test ===\n", summary.to_string())
    print(f"\n=== paired block bootstrap (final - baseline), {args.boot} resamples of hours ===\n", boot.round(4).to_string())
    print("\n=== calibration of the final model ===\n", calib.round(4).to_string(index=False))
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
