"""Post-review diagnostic: split the final-pass feature block into spatial and
non-spatial (pass-type/contextual) parts and quantify where the path gain sits.

Added 2026-12-16 in response to the v5 review reports (C report §2 item 1,
WB report §2 item 6), which asked whether the final-pass block's contribution
is near-shot spatial information or pass-type (tactical/contextual) information.

Design (identical protocol to 04_modeling/03_train_cv.py, no parameter changed):
- sample: open-play shots, same rows as the main analysis;
- outer: StratifiedGroupKFold(5, shuffle=True, random_state=master seed) grouped
  by match_id;
- inner: RandomizedSearchCV, C grid {0.01,0.03,0.1,0.3,1,3}, n_iter=10,
  GroupKFold(5), refit=False; the outer estimator is refit on the full outer
  training fold with the selected C (same as model_zoo.nested_oof);
- metrics: out-of-fold log loss, Brier, AUC; paired match-clustered bootstrap
  (500 replicates, master seed) versus B2. For the combined model B2+S+C two
  conditional contrasts are also reported (columns d_logloss_addC_afterS and
  d_logloss_addS_afterC, added 2026-12-17 after the v6 review): C added to
  B2+S, and S added to B2+C, with 500-replicate paired match-clustered
  bootstrap intervals. These conditional increments depend on entry order and
  are not additive.

Variants (all L2-penalised logistic regression, median impute + standardise):
- B2            : shot geometry/context (6)
- B2+F          : B2 + last-pass flag (7)
- B2+S          : B2 + final-pass spatial 7 (start/end coordinates, distance,
                  forward displacement, angle at the shot location)
- B2+C          : B2 + final-pass contextual 7 (cross, cut-back, switch of play,
                  through-ball type, pass height, received by shooter, seconds
                  since previous pass)
- B2+S+C        : B2 + the 14 spatial/contextual final-pass features
- B2+S+C+F      : B2 + the complete 15-feature final-pass block (equals B2 plus
                  the `last_pass` block of feature_blocks.json)
- M1            : B2 + path structure (14) + final pass (15) + rhythm (4)

Outputs
-------
07_figures_tables/tables/tabS25_finalpass_split.csv (+ provenance)
04_modeling/results/finalpass_split_oof.parquet
09_logs/07e_finalpass_split.log
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "00_core"))
import metrics as M  # noqa: E402
import model_zoo as mz  # noqa: E402
from paths import LOGS, MODEL_DIR, TABLES, write_table  # noqa: E402

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
LOG = LOGS / "07e_finalpass_split.log"

SPATIAL = ["lp_start_x", "lp_start_y", "lp_end_x", "lp_end_y",
           "lp_distance", "lp_forward", "lp_angle_goal"]
CONTEXT = ["lp_is_cross", "lp_is_cutback", "lp_is_switch", "lp_is_through_ball",
           "lp_height", "lp_to_shooter", "sec_since_last_pass"]
FLAG = ["has_last_pass"]


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def nested_oof_cols(cols: list[str], df: pd.DataFrame, y: np.ndarray, cfg: dict,
                    seed: int, n_iter: int = 10) -> tuple[np.ndarray, list[dict]]:
    X = df[cols].astype("float32").to_numpy()
    groups = df["match_id"].to_numpy()
    oof = np.full(len(df), np.nan)
    chosen: list[dict] = []
    splitter = mz.outer_splitter(cfg["cv"]["outer_folds"], seed)
    for k, (tr, te) in enumerate(splitter.split(X, y, groups), 1):
        search = mz.make_search("M1", cfg, seed + k, n_iter)
        search.fit(X[tr], y[tr], groups=groups[tr])
        params = mz.strip_prefix(search.best_params_)
        est = mz.make_estimator("M1", params, seed)
        est.fit(X[tr], y[tr])
        oof[te] = est.predict_proba(X[te])[:, 1]
        chosen.append({"fold": k, "params": params})
    return oof, chosen


def main() -> int:
    t0 = time.time()
    cfg = mz.load_config()
    seed = cfg["seeds"]["master"]
    df = mz.load_shots("open_play", cfg)
    y = df["is_goal"].to_numpy().astype(int)
    b2 = list(mz.FEATURE_SETS["B2"])
    log(f"shots={len(df)} matches={df.match_id.nunique()} goals={int(y.sum())} seed={seed}")

    variants: dict[str, list[str]] = {
        "B2": b2,
        "B2+F": b2 + FLAG,
        "B2+S": b2 + SPATIAL,
        "B2+C": b2 + CONTEXT,
        "B2+S+C": b2 + SPATIAL + CONTEXT,
        "B2+S+C+F": b2 + SPATIAL + CONTEXT + FLAG,
        "M1": list(mz.FEATURE_SETS["M1"]),
    }
    # sanity: the complete final-pass block equals the registered last_pass block
    assert set(variants["B2+S+C+F"]) == set(b2 + mz.BLOCK["last_pass"])

    oof = pd.DataFrame({"match_id": df["match_id"].to_numpy(),
                        "is_goal": y})
    chosen_all: dict[str, list[dict]] = {}
    for name, cols in variants.items():
        ts = time.time()
        p, chosen = nested_oof_cols(cols, df, y, cfg, seed)
        oof[f"p_{name}"] = p
        chosen_all[name] = chosen
        log(f"{name:10s} k={len(cols):2d} done in {time.time() - ts:5.1f}s "
            f"params={[c['params']['C'] for c in chosen]}")

    oof.to_parquet(MODEL_DIR / "results" / "finalpass_split_oof.parquet", index=False)

    clusters = df["match_id"].to_numpy()
    p_b2 = oof["p_B2"].to_numpy()
    rows = []
    for name, cols in variants.items():
        p = oof[f"p_{name}"].to_numpy()
        r = {"variant": name, "n_features": len(cols), "n": int(len(y)),
             "log_loss": round(M.log_loss(y, p), 5), "brier": round(M.brier(y, p), 5),
             "auc": round(M.auc(y, p), 5)}
        if name != "B2":
            bl = M.paired_cluster_bootstrap(y, p, p_b2, clusters, stat=M.log_loss,
                                            n_reps=500, seed=seed)
            bb = M.paired_cluster_bootstrap(y, p, p_b2, clusters, stat=M.brier,
                                            n_reps=500, seed=seed)
            r.update({
                "d_logloss_vs_B2": round(bl["diff"], 5),
                "d_logloss_lo": round(bl["lo"], 5),
                "d_logloss_hi": round(bl["hi"], 5),
                "p_logloss": round(bl["p"], 4),
                "d_brier_vs_B2": round(bb["diff"], 5),
                "d_brier_lo": round(bb["lo"], 5),
                "d_brier_hi": round(bb["hi"], 5),
            })
        rows.append(r)
    tab = pd.DataFrame(rows)
    # Conditional increments (added 2026-12-17): C given S, and S given C.
    # Both are contrasts within the same OOF predictions; entry-order dependent,
    # not an additive decomposition.
    for hi_name, base_name, tag in [("B2+S+C", "B2+S", "addC_afterS"),
                                    ("B2+S+C", "B2+C", "addS_afterC")]:
        rc = M.paired_cluster_bootstrap(
            y, oof[f"p_{hi_name}"].to_numpy(), oof[f"p_{base_name}"].to_numpy(),
            clusters, stat=M.log_loss, n_reps=500, seed=seed)
        mask = tab["variant"] == hi_name
        tab.loc[mask, f"d_logloss_{tag}"] = round(rc["diff"], 5)
        tab.loc[mask, f"d_logloss_{tag}_lo"] = round(rc["lo"], 5)
        tab.loc[mask, f"d_logloss_{tag}_hi"] = round(rc["hi"], 5)
        tab.loc[mask, f"p_{tag}"] = round(rc["p"], 4)
    write_table(tab, "tabS25_finalpass_split",
                "07_figures_tables/07e_finalpass_split_2026-12-16.py")
    (MODEL_DIR / "results" / "finalpass_split_params.json").write_text(
        json.dumps({"seed": seed, "chosen": chosen_all}, indent=2), encoding="utf-8")
    log("\n" + tab.to_string(index=False))
    log(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
