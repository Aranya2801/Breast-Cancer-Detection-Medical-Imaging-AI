"""Metrics, confidence intervals and a couple of clinical-utility helpers."""
import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve


def expected_calibration_error(y, p, n_bins=10):
    """Equal-width ECE. Fine for a sanity check, noisy on small test sets."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return ece


def threshold_metrics(y, p, thr):
    y, pred = np.asarray(y), (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    return {"sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv,
            "accuracy": (tp + tn) / len(y), "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def summary(y, p, thr=0.5):
    out = {
        "auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "ece": expected_calibration_error(y, p),
    }
    out.update(threshold_metrics(y, p, thr))
    return out


def threshold_for_sensitivity(y, p, target=0.98):
    """Highest threshold that still reaches `target` sensitivity on (y, p).

    Pick this on training / out-of-fold predictions only, then freeze it.
    """
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target)[0]
    t = thr[ok[0]]
    return float(min(t, 1.0))


def bootstrap_ci(y, p, fn, n_boot=2000, seed=0, alpha=0.05):
    """Percentile bootstrap CI for any metric fn(y, p). Resamples are stratified
    so every replicate has both classes."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(fn(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(fn(y, p)), float(lo), float(hi)


# --- DeLong test for two correlated AUCs (Sun & Xu 2014 fast version) -------

def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong_test(y, p1, p2):
    """Two-sided p-value for H0: AUC(p1) == AUC(p2) on the same cases."""
    y = np.asarray(y)
    preds = np.vstack([p1, p2])
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(diff), 1.0
    z = diff / np.sqrt(var)
    return float(diff), float(2 * stats.norm.sf(abs(z)))


def net_benefit(y, p, thresholds):
    """Decision curve analysis (Vickers & Elkin 2006)."""
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    nb = []
    for t in thresholds:
        pred = p >= t
        tp = (pred & (y == 1)).sum()
        fp = (pred & (y == 0)).sum()
        nb.append(tp / n - fp / n * t / (1 - t))
    return np.array(nb)
