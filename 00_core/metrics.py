"""Probabilistic scoring rules, calibration diagnostics and cluster bootstrap.

All metrics take ``y`` in {0,1} and predicted probability ``p`` in (0,1).
Definitions are fixed in this module and shared by all stages.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import log_loss as _sk_log_loss
from sklearn.metrics import roc_auc_score

EPS = 1e-6


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def log_loss(y, p) -> float:
    return float(_sk_log_loss(np.asarray(y), _clip(p), labels=[0, 1]))


def brier(y, p) -> float:
    y = np.asarray(y, dtype=float)
    return float(np.mean((_clip(p) - y) ** 2))


def auc(y, p) -> float:
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, p))


def accuracy(y, p, threshold: float = 0.5) -> float:
    return float(np.mean((np.asarray(p) >= threshold) == np.asarray(y)))


# --------------------------------------------------------------------------- #
# calibration diagnostics
# --------------------------------------------------------------------------- #
def ece_equal_width(y, p, bins: int = 10) -> float:
    """Expected calibration error with fixed equal-width bins on [0, 1]."""
    y = np.asarray(y, dtype=float)
    p = _clip(p)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    n = len(y)
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.sum() / n * abs(y[m].mean() - p[m].mean())
    return float(ece)


def ece_equal_count(y, p, bins: int = 10) -> float:
    """ECE with equal-frequency bins (robustness check S2)."""
    y = np.asarray(y, dtype=float)
    p = _clip(p)
    order = np.argsort(p)
    groups = np.array_split(order, bins)
    ece = 0.0
    n = len(y)
    for g in groups:
        if len(g):
            ece += len(g) / n * abs(y[g].mean() - p[g].mean())
    return float(ece)


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """Cox calibration: logit(y) ~ a + b * logit(p).  Ideal: a=0, b=1."""
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y, dtype=int)
    lp = np.log(_clip(p) / (1 - _clip(p))).reshape(-1, 1)
    if y.min() == y.max():
        return float("nan"), float("nan")
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(lp, y)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def murphy_decomposition(y, p, bins: int = 10) -> dict:
    """Murphy (1973) partition of the Brier score on decile-binned forecasts.

    REL: reliability (calibration error), RES: resolution (discrimination),
    UNC: uncertainty (base rate).

    The identity ``BS_binned = REL - RES + UNC`` is exact only for discrete
    (binned) forecasts, which is the standard formulation. Applying the same
    formula to raw continuous forecasts leaves a covariance term inside each
    bin; that gap is reported separately as ``binning_gap`` and is NOT used in
    the external-vs-internal accounting.
    """
    y = np.asarray(y, dtype=float)
    p = _clip(p)
    n = len(y)
    base = y.mean()
    order = np.argsort(p)
    groups = np.array_split(order, bins)
    rel = res = 0.0
    p_binned = np.empty(n)
    for g in groups:
        if len(g):
            pb, yb = p[g].mean(), y[g].mean()
            p_binned[g] = pb
            rel += len(g) / n * (yb - pb) ** 2
            res += len(g) / n * (yb - base) ** 2
    unc = base * (1 - base)
    bs_binned = float(np.mean((p_binned - y) ** 2))
    bs_direct = float(np.mean((p - y) ** 2))
    return {
        "rel": float(rel),
        "res": float(res),
        "unc": float(unc),
        "brier_binned": bs_binned,
        "brier_direct": bs_direct,
        "binning_gap": float(bs_direct - bs_binned),
        "identity_residual": float(bs_binned - (rel - res + unc)),
    }


def net_benefit(y, p, thresholds) -> np.ndarray:
    """Decision-curve net benefit: TP/n - FP/n * pt/(1-pt)."""
    y = np.asarray(y, dtype=int)
    p = _clip(p)
    n = len(y)
    out = []
    for pt in np.atleast_1d(thresholds):
        pred = p >= pt
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * (pt / (1 - pt)))
    return np.asarray(out, dtype=float)


def threshold_grid(cfg: dict, key: str = "decision_thresholds") -> np.ndarray:
    g = cfg["metrics"][key]
    return np.round(np.arange(g["start"], g["stop"] + 1e-9, g["step"]), 4)


# --------------------------------------------------------------------------- #
# cluster bootstrap (by match_id)
# --------------------------------------------------------------------------- #
def _cluster_index(clusters) -> tuple[np.ndarray, np.ndarray]:
    """Return (unique_cluster_ids, rowwise cluster code)."""
    codes, uniq = __import__("pandas").factorize(clusters)
    return uniq, codes


@dataclass
class BootstrapResult:
    point: float
    lo: float
    hi: float
    reps: np.ndarray

    def as_dict(self, prefix: str = "") -> dict:
        return {
            f"{prefix}point": self.point,
            f"{prefix}lo": self.lo,
            f"{prefix}hi": self.hi,
        }


def cluster_bootstrap(y, p, clusters, stat=log_loss, n_reps: int = 1000,
                      seed: int = 20261212, fast: bool = True) -> BootstrapResult:
    """Percentile bootstrap resampling whole matches.

    ``fast`` uses per-cluster additivity for log loss / Brier; other statistics
    fall back to rebuilding the resampled arrays.
    """
    y = np.asarray(y)
    p = _clip(p)
    uniq, codes = _cluster_index(clusters)
    k = len(uniq)
    rng = np.random.default_rng(seed)
    point = float(stat(y, p))

    additive = fast and stat in (log_loss, brier)
    if additive:
        if stat is brier:
            contrib = (p - y) ** 2
            agg = np.bincount(codes, weights=contrib, minlength=k)
        else:
            contrib = -(y * np.log(p) + (1 - y) * np.log(1 - p))
            agg = np.bincount(codes, weights=contrib, minlength=k)
        cnt = np.bincount(codes, minlength=k).astype(float)
        reps = np.empty(n_reps)
        for r in range(n_reps):
            take = rng.integers(0, k, k)
            reps[r] = agg[take].sum() / cnt[take].sum()
    else:
        by_cluster = [np.where(codes == c)[0] for c in range(k)]
        reps = np.empty(n_reps)
        for r in range(n_reps):
            take = rng.integers(0, k, k)
            idx = np.concatenate([by_cluster[t] for t in take])
            reps[r] = float(stat(y[idx], p[idx]))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return BootstrapResult(point, float(lo), float(hi), reps)


def paired_cluster_bootstrap(y, p_a, p_b, clusters, stat=log_loss,
                             n_reps: int = 1000, seed: int = 20261212) -> dict:
    """Paired difference stat(A) - stat(B) on identical resamples.

    Returns the point difference, its 95% CI and a two-sided bootstrap p-value.
    """
    y = np.asarray(y)
    p_a, p_b = _clip(p_a), _clip(p_b)
    uniq, codes = _cluster_index(clusters)
    k = len(uniq)
    rng = np.random.default_rng(seed)
    point = float(stat(y, p_a) - stat(y, p_b))
    by_cluster = [np.where(codes == c)[0] for c in range(k)]
    reps = np.empty(n_reps)
    for r in range(n_reps):
        take = rng.integers(0, k, k)
        idx = np.concatenate([by_cluster[t] for t in take])
        reps[r] = float(stat(y[idx], p_a[idx]) - stat(y[idx], p_b[idx]))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    p_val = float(2 * min((reps <= 0).mean(), (reps >= 0).mean()))
    return {"diff": point, "lo": float(lo), "hi": float(hi), "p": min(p_val, 1.0),
            "reps": reps}


def summarize(y, p, clusters, cfg: dict, seed: int, n_reps: int | None = None) -> dict:
    """Full metric bundle with cluster-bootstrap CIs for one prediction vector."""
    n_reps = n_reps or cfg["seeds"]["bootstrap_replicates"]
    bins = cfg["metrics"]["calibration_bins"]
    out = {"n": int(len(y)), "n_events": int(np.sum(y)),
           "goal_rate": float(np.mean(y))}
    for name, fn, fast in (("log_loss", log_loss, True), ("brier", brier, True)):
        bs = cluster_bootstrap(y, p, clusters, stat=fn, n_reps=n_reps, seed=seed, fast=fast)
        out[name] = bs.point
        out[f"{name}_lo"] = bs.lo
        out[f"{name}_hi"] = bs.hi
    out["auc"] = auc(y, p)
    bs_auc = cluster_bootstrap(y, p, clusters, stat=auc, n_reps=min(n_reps, 300),
                               seed=seed, fast=False)
    out["auc_lo"], out["auc_hi"] = bs_auc.lo, bs_auc.hi
    out["accuracy"] = accuracy(y, p)
    out["ece"] = ece_equal_width(y, p, bins)
    out["ece_eqcount"] = ece_equal_count(y, p, bins)
    inter, slope = calibration_slope_intercept(y, p)
    out["cal_intercept"], out["cal_slope"] = inter, slope
    d = murphy_decomposition(y, p, bins)
    out.update({f"murphy_{k}": v for k, v in d.items()})
    return out
