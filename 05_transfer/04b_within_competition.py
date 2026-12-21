"""Within-competition baseline for the transfer contrast.

The pooled internal CV (04_modeling) answers "how much is the path worth when
other competitions are also available". For the retention ratio in H2 the
denominator should instead be "how much is the path worth when *only this
competition's own* matches are available". This script computes that quantity
with a 5-fold grouped CV restricted to each competition and joins it with the
leave-one-competition-out results to build the strict retention table.

Outputs
-------
05_transfer/results/within_competition_cv.parquet
07_figures_tables/tables/tab3e_within_vs_external.csv
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "00_core"))
import metrics as M  # noqa: E402
import model_zoo as mz  # noqa: E402
from paths import LOGS, MODEL_DIR, TABLES, write_table  # noqa: E402

warnings.filterwarnings("ignore")
RESULTS = ROOT / "05_transfer" / "results"
LOG = LOGS / "04b_within_competition.log"
MIN_GAIN_FOR_RATIO = 0.002


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> int:
    cfg = mz.load_config()
    seed = cfg["seeds"]["master"]
    frozen = json.loads((MODEL_DIR / "results" / "hyperparameters_frozen.json")
                        .read_text(encoding="utf-8"))["frozen_params"]
    df = mz.load_shots("open_play", cfg)
    rows = []
    pred_frames = []
    for key, g in df.groupby("competition_key"):
        g = g.reset_index(drop=True)
        if len(g) < 400 or g["is_goal"].nunique() < 2:
            continue
        y = g["is_goal"].to_numpy().astype(int)
        clusters = g["match_id"].to_numpy()
        rec = {"competition_key": key, "n": len(g),
               "n_matches": int(g.match_id.nunique()),
               "goal_rate": float(y.mean())}
        preds = {}
        for name in ("B1", "B2", "M1"):
            # Hyperparameters are re-selected INSIDE the competition: applying the
            # strength tuned on 32k pooled shots to a 400-shot tournament would
            # systematically overfit and understate the path value.
            p, chosen = mz.nested_oof(name, g, y, cfg, seed, n_iter=6)
            preds[name] = p
            rec[f"ll_{name}"] = M.log_loss(y, p)
            rec[f"brier_{name}"] = M.brier(y, p)
            rec[f"auc_{name}"] = M.auc(y, p)
            rec[f"params_{name}"] = json.dumps(mz.strip_prefix(chosen[0]["params"]))
        # cluster-bootstrap CI for the two within-competition gains
        # (argument order gives gain = LL(baseline) - LL(model), positive = model better)
        b_pos = M.paired_cluster_bootstrap(y, preds["B1"], preds["B2"], clusters,
                                           stat=M.log_loss, n_reps=500, seed=seed)
        b_path = M.paired_cluster_bootstrap(y, preds["B2"], preds["M1"], clusters,
                                            stat=M.log_loss, n_reps=500, seed=seed)
        rec["gain_position_within_ci"] = f"[{b_pos['lo']:.4f}, {b_pos['hi']:.4f}]"
        rec["gain_path_within_ci"] = f"[{b_path['lo']:.4f}, {b_path['hi']:.4f}]"
        rec["gain_path_within_p"] = round(b_path["p"], 4)
        rec["gain_position_int"] = rec["ll_B1"] - rec["ll_B2"]
        rec["gain_path_int"] = rec["ll_B2"] - rec["ll_M1"]
        rows.append(rec)
        pred_frames.append(pd.DataFrame({
            "competition_key": key, "match_id": clusters, "is_goal": y,
            "p_B1": preds["B1"], "p_B2": preds["B2"], "p_M1": preds["M1"]}))
        log(f"{key}: n={len(g)} gain_pos={rec['gain_position_int']:.4f} "
            f"gain_path={rec['gain_path_int']:.4f} p={rec['gain_path_within_p']}")

    pd.concat(pred_frames).to_parquet(RESULTS / "within_competition_oof.parquet", index=False)

    within = pd.DataFrame(rows)
    within.to_parquet(RESULTS / "within_competition_cv.parquet", index=False)

    ext = pd.read_parquet(RESULTS / "transfer_metrics.parquet")
    ext = ext[(ext.block == "LOO")].pivot_table(
        index="target", columns="model", values="log_loss")
    ext = ext.reset_index().rename(columns={"target": "competition_key"})
    ext = ext.rename(columns={m: f"ll_{m}_ext" for m in ("B1", "B2", "M1")})
    m = within.merge(ext, on="competition_key", how="inner")

    out = []
    for _, r in m.iterrows():
        gp_i = r["gain_position_int"]
        gh_i = r["gain_path_int"]
        gp_e = r["ll_B1_ext"] - r["ll_B2_ext"]
        gh_e = r["ll_B2_ext"] - r["ll_M1_ext"]
        out.append({
            "competition_key": r["competition_key"], "n": int(r["n"]),
            "gain_position_within": round(gp_i, 4),
            "gain_position_within_ci": r["gain_position_within_ci"],
            "gain_path_within": round(gh_i, 4),
            "gain_path_within_ci": r["gain_path_within_ci"],
            "gain_path_within_p": r["gain_path_within_p"],
            "gain_position_external": round(gp_e, 4),
            "gain_path_external": round(gh_e, 4),
            "retention_position": round(gp_e / gp_i, 4) if abs(gp_i) >= MIN_GAIN_FOR_RATIO else np.nan,
            "retention_path": round(gh_e / gh_i, 4) if abs(gh_i) >= MIN_GAIN_FOR_RATIO else np.nan,
            "delta_ll_M1_within_to_external": round(r["ll_M1_ext"] - r["ll_M1"], 4),
        })
    tab = pd.DataFrame(out).sort_values("retention_path")
    write_table(tab.round(4), "tab3e_within_vs_external", "05_transfer/04b_within_competition.py")
    log("\n" + tab.round(4).to_string(index=False))

    for col in ("retention_position", "retention_path"):
        s = tab[col].dropna()
        if len(s):
            log(f"{col}: median={s.median():.3f} mean={s.mean():.3f} n={len(s)} "
                f"share>=1={float((s >= 1).mean()):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
