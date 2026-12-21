"""ECE aggregation sensitivity (2026-12-14): why the 0.02 threshold is not decidable here.

The manuscript compares the external ECE of M1 (0.0203) with the pre-set 0.02 line
and calls it "borderline". That comparison silently depends on two choices that the
frozen config does not fix:

  aggregation   pooled over all external rows (0.0072) vs mean of per-target ECE (0.0203)
  bin occupancy fewer shots per bin inflates ECE (finite-sample upward bias)

This script quantifies both, so the paper can report the two numbers and stop
treating a +0.0003 excess as evidence in either direction.

Outputs: tabS10_ece_aggregation.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "00_core"))

import metrics as M  # noqa: E402
from paths import TABLES, write_table  # noqa: E402

SEED = 20261212
B_SUB = 400
B_MATCH = 1000
THRESHOLD = 0.02


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    tp = pd.read_parquet(ROOT / "05_transfer" / "results" / "transfer_predictions.parquet")
    sub = tp[(tp.block == "LOO") & (tp.model == "M1")][["target", "match_id", "is_goal", "p"]]

    y_all = sub["is_goal"].to_numpy()
    p_all = sub["p"].to_numpy()
    pooled = M.ece_equal_width(y_all, p_all)

    per = {}
    prep = {}
    for k, g in sub.groupby("target"):
        y, p = g["is_goal"].to_numpy(), g["p"].to_numpy()
        per[k] = M.ece_equal_width(y, p)
        um, inv = np.unique(g["match_id"].to_numpy(), return_inverse=True)
        order = np.argsort(inv, kind="stable")
        starts = np.searchsorted(inv[order], np.arange(len(um)))
        ends = np.searchsorted(inv[order], np.arange(len(um)), side="right")
        prep[k] = (y, p, order, starts, ends, len(um))
    per_mean = float(np.mean(list(per.values())))
    vals = np.array(list(per.values()))

    rng = np.random.default_rng(SEED)
    rows = [
        {"quantity": "ece_pooled_10bin", "value": round(float(pooled), 4), "n_boot": 0,
         "detail": "all 19 LOO targets pooled; this is the number shown in fig.1 legend"},
        {"quantity": "ece_per_target_mean", "value": round(per_mean, 4), "n_boot": 0,
         "detail": "unweighted mean of 19 per-target ECE; this is the number in table 5 / S2.6"},
        {"quantity": "ece_per_target_min", "value": round(float(vals.min()), 4), "n_boot": 0,
         "detail": f"target {min(per, key=per.get)}"},
        {"quantity": "ece_per_target_p25", "value": round(float(np.percentile(vals, 25)), 4), "n_boot": 0, "detail": ""},
        {"quantity": "ece_per_target_median", "value": round(float(np.median(vals)), 4), "n_boot": 0, "detail": ""},
        {"quantity": "ece_per_target_p75", "value": round(float(np.percentile(vals, 75)), 4), "n_boot": 0, "detail": ""},
        {"quantity": "ece_per_target_max", "value": round(float(vals.max()), 4), "n_boot": 0,
         "detail": f"target {max(per, key=per.get)}"},
        {"quantity": "n_targets_above_threshold", "value": int((vals > THRESHOLD).sum()), "n_boot": 0,
         "detail": f"of {len(vals)} targets, ECE > {THRESHOLD}"},
        {"quantity": "aggregation_gap", "value": round(per_mean - pooled, 4), "n_boot": 0,
         "detail": "per_target_mean - pooled; 40x larger than the 0.0003 excess over threshold"},
    ]
    log(f"pooled={pooled:.4f} per-target mean={per_mean:.4f}")

    # (a) match-level subsampling: remove information WITHOUT duplicating matches
    for frac in (0.8, 0.5):
        acc = np.empty(B_SUB)
        for b in range(B_SUB):
            per_b = []
            for k, (y, p, order, starts, ends, nm) in prep.items():
                keep = np.sort(rng.choice(nm, max(2, int(round(frac * nm))), replace=False))
                idx = np.concatenate([order[starts[i]:ends[i]] for i in keep])
                per_b.append(M.ece_equal_width(y[idx], p[idx]))
            acc[b] = float(np.mean(per_b))
        lo, hi = np.percentile(acc, [2.5, 97.5])
        rows.append({"quantity": f"subsample_{int(frac*100)}pct_center",
                     "value": round(float(acc.mean()), 4), "n_boot": B_SUB,
                     "detail": f"2.5-97.5 pct {lo:.4f}-{hi:.4f}; fewer matches -> higher ECE"})
        log(f"subsample {frac}: center={acc.mean():.4f} [{lo:.4f},{hi:.4f}]")

    # (b) cluster bootstrap with replacement: same direction, larger, reported to show
    #     why a naive percentile interval cannot be used as a test against 0.02
    acc = np.empty(B_MATCH)
    for b in range(B_MATCH):
        per_b = []
        for k, (y, p, order, starts, ends, nm) in prep.items():
            pick = rng.integers(0, nm, nm)
            idx = np.concatenate([order[starts[i]:ends[i]] for i in pick])
            per_b.append(M.ece_equal_width(y[idx], p[idx]))
        acc[b] = float(np.mean(per_b))
    lo, hi = np.percentile(acc, [2.5, 97.5])
    rows.append({"quantity": "match_bootstrap_center", "value": round(float(acc.mean()), 4),
                 "n_boot": B_MATCH,
                 "detail": f"2.5-97.5 pct {lo:.4f}-{hi:.4f}; re-drawn matches duplicate rows, "
                           "so the centre sits above the estimate and the interval cannot test 0.02"})
    log(f"match bootstrap: center={acc.mean():.4f} [{lo:.4f},{hi:.4f}]")

    out = pd.DataFrame(rows)
    out["value"] = pd.Series(list(out["value"]), dtype="object")  # keep 7 as 7, not 7.0
    write_table(out, "tabS10_ece_aggregation", "07_figures_tables/07c_ece_aggregation.py")
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
