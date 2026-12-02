"""Metrics for a calibrated CTR model."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def ece(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ids = np.digitize(p, bins[1:-1], right=True)
    out = 0.0
    for b in range(n_bins):
        m = ids == b
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


def ece_quantile(y, p, n_bins=20):
    """ECE with equal-count bins. With CTR ~7%, equal-width bins over [0, 1] put nearly all rows in one bin."""
    order = np.argsort(p)
    out = 0.0
    for idx in np.array_split(order, n_bins):
        out += len(idx) / len(y) * abs(y[idx].mean() - p[idx].mean())
    return float(out)


def lift_at(y, p, frac):
    k = max(1, int(len(y) * frac))
    top = y[np.argsort(-p)[:k]]
    return float(top.mean() / y.mean())


def all_metrics(y, p) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    auc = roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5
    return {
        "logloss": log_loss(y, p), "brier": brier_score_loss(y, p), "roc_auc": auc,
        "pr_auc": average_precision_score(y, p), "ece": ece(y, p), "ece_q20": ece_quantile(y, p),
        "lift@1%": lift_at(y, p, 0.01), "lift@10%": lift_at(y, p, 0.10),
    }
