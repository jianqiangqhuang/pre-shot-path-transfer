"""Statistical tests: DeLong for paired AUC, distribution-shift measures,
and the domain-classifier AUC used as an omnibus covariate-shift statistic.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# DeLong test (paired ROC comparison)
# --------------------------------------------------------------------------- #
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = t
    return out


def _fast_delong(pred: np.ndarray, n_pos: int) -> tuple[np.ndarray, np.ndarray]:
    """pred: (k, n) with positives first. Returns (aucs, covariance)."""
    k, n = pred.shape
    n_neg = n - n_pos
    tx = np.empty((k, n_pos))
    ty = np.empty((k, n_neg))
    tz = np.empty((k, n))
    for r in range(k):
        tx[r] = _compute_midrank(pred[r, :n_pos])
        ty[r] = _compute_midrank(pred[r, n_pos:])
        tz[r] = _compute_midrank(pred[r])
    aucs = tz[:, :n_pos].sum(axis=1) / n_pos / n_neg - (n_pos + 1.0) / (2.0 * n_neg)
    v01 = (tz[:, :n_pos] - tx) / n_neg
    v10 = 1.0 - (tz[:, n_pos:] - ty) / n_pos
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / n_pos + sy / n_neg
    return aucs, np.atleast_2d(cov)


def delong_test(y, p_a, p_b) -> dict:
    """Two-sided DeLong test for the difference of two paired AUCs."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y)  # positives first
    pred = np.vstack([np.asarray(p_a)[order], np.asarray(p_b)[order]])
    n_pos = int(y.sum())
    aucs, cov = _fast_delong(pred, n_pos)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
                "z": float("nan"), "p": float("nan")}
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    from scipy.stats import norm

    p_val = 2 * (1 - norm.cdf(abs(z)))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
            "z": float(z), "p": float(p_val)}


# --------------------------------------------------------------------------- #
# covariate shift
# --------------------------------------------------------------------------- #
def smd(x_s, x_t) -> float:
    """Standardised mean difference (source vs target)."""
    x_s = np.asarray(x_s, dtype=float)
    x_t = np.asarray(x_t, dtype=float)
    x_s = x_s[np.isfinite(x_s)]
    x_t = x_t[np.isfinite(x_t)]
    if len(x_s) < 2 or len(x_t) < 2:
        return float("nan")
    pooled = np.sqrt((x_s.var(ddof=1) + x_t.var(ddof=1)) / 2)
    if pooled == 0:
        return 0.0
    return float((x_s.mean() - x_t.mean()) / pooled)


def ks_statistic(x_s, x_t) -> float:
    from scipy.stats import ks_2samp

    x_s = np.asarray(x_s, dtype=float)
    x_t = np.asarray(x_t, dtype=float)
    x_s = x_s[np.isfinite(x_s)]
    x_t = x_t[np.isfinite(x_t)]
    if len(x_s) < 2 or len(x_t) < 2:
        return float("nan")
    return float(ks_2samp(x_s, x_t).statistic)


def domain_auc(X_s, X_t, groups, seed: int = 20261212, max_n: int = 4000) -> float:
    """5-fold grouped CV AUC of a source-vs-target logistic classifier.

    0.5 = no shift, 1.0 = perfectly separable distributions. Each side is
    subsampled to at most ``max_n`` rows (seeded) so that the statistic stays
    cheap; the subsample only estimates separability, not a model of interest.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X_s = np.asarray(X_s, dtype=float)
    X_t = np.asarray(X_t, dtype=float)
    groups = np.asarray(groups)
    n_s = len(X_s)
    g_s, g_t = groups[:n_s], groups[n_s:]
    rng = np.random.default_rng(seed)
    if n_s > max_n:
        i = rng.choice(n_s, max_n, replace=False)
        X_s, g_s = X_s[i], g_s[i]
    if len(X_t) > max_n:
        i = rng.choice(len(X_t), max_n, replace=False)
        X_t, g_t = X_t[i], g_t[i]
    X_all = np.vstack([X_s, X_t])
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.r_[np.zeros(len(X_s), dtype=int), np.ones(len(X_t), dtype=int)]
    groups = np.r_[g_s, g_t]
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        return float("nan")
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X_all, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        pipe = make_pipeline(StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=500))
        pipe.fit(X_all[tr], y[tr])
        oof[te] = pipe.predict_proba(X_all[te])[:, 1]
    m = np.isfinite(oof)
    if len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], oof[m]))
