"""Internal evaluation: nested grouped cross-validation for B0-B3, M1-M2.

Protocol
--------
Outer: 5-fold StratifiedGroupKFold on match_id (test fold never touched).
Inner: 3-5 fold GroupKFold used only for hyperparameter search inside each
       outer training set (randomized search, fixed seed).

Outputs
-------
04_modeling/results/oof_predictions.parquet
04_modeling/results/hyperparameters_frozen.json
07_figures_tables/tables/tab1_sample_description.csv
07_figures_tables/tables/tab2_internal_performance.csv
07_figures_tables/tables/tab2b_model_comparisons.csv
07_figures_tables/tables/tabS1_internal_by_competition.csv
07_figures_tables/tables/tabS2_style_confound.csv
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
from paths import LOGS, MODEL_DIR, PAPER, write_table  # noqa: E402
from stats_utils import delong_test  # noqa: E402

warnings.filterwarnings("ignore")
RESULTS = MODEL_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
LOG = LOGS / "03_train_cv.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def modal_params(chosen: list[dict]) -> dict:
    """Most frequent configuration across outer folds; ties -> best mean rank."""
    if not chosen:
        return {}
    keys = sorted({k for c in chosen for k in c["params"]})
    if not keys:
        return {}
    frame = pd.DataFrame([{k: c["params"].get(k) for k in keys} for c in chosen])
    combo = frame.astype(str).agg("|".join, axis=1)
    best = combo.value_counts().index[0]
    out = {}
    for k, v in zip(keys, best.split("|")):
        try:
            out[k] = json.loads(v)
        except Exception:  # noqa: BLE001
            out[k] = v
    return out


def main() -> int:
    t0 = time.time()
    cfg = mz.load_config()
    seed = cfg["seeds"]["master"]
    df = mz.load_shots("open_play", cfg)
    y = df["is_goal"].to_numpy().astype(int)
    log(f"open-play shots={len(df)} matches={df.match_id.nunique()} "
        f"goal_rate={y.mean():.4f}")

    # ---------------- table 1: sample description ----------------------------
    tab1 = (df.groupby(["competition_key", "gender", "level", "era"])
              .agg(matches=("match_id", "nunique"), shots=("is_goal", "size"),
                   goals=("is_goal", "sum"))
              .reset_index())
    tab1["goal_rate"] = (tab1["goals"] / tab1["shots"]).round(4)
    tab1["xg_mean"] = df.groupby("competition_key")["statsbomb_xg"].mean().round(4).reindex(
        tab1["competition_key"]).to_numpy()
    write_table(tab1, "tab1_sample_description", "04_modeling/03_train_cv.py")
    log(f"tab1 rows={len(tab1)}")

    # ---------------- nested CV --------------------------------------------
    oof = pd.DataFrame({
        "match_id": df["match_id"], "competition_key": df["competition_key"],
        "gender": df["gender"], "is_goal": y, "statsbomb_xg": df["statsbomb_xg"].to_numpy(),
    })
    oof["p_B3"] = df["statsbomb_xg"].to_numpy()  # provider xG, never trained
    chosen_all: dict[str, list[dict]] = {}
    for name in mz.ALL_MODELS:
        ts = time.time()
        n_iter = 6 if name == "M2" else 10
        preds, chosen = mz.nested_oof(name, df, y, cfg, seed, n_iter=n_iter)
        oof[f"p_{name}"] = preds
        chosen_all[name] = chosen
        log(f"{name} done in {time.time() - ts:.0f}s, params={modal_params(chosen)}")

    oof.to_parquet(RESULTS / "oof_predictions.parquet", index=False)

    frozen = {k: modal_params(v) for k, v in chosen_all.items()}
    (RESULTS / "hyperparameters_frozen.json").write_text(
        json.dumps({"frozen_params": frozen, "per_fold": chosen_all}, indent=2),
        encoding="utf-8")
    log(f"frozen hyperparameters: {frozen}")

    # ---------------- table 2: internal performance -------------------------
    clusters = oof["match_id"].to_numpy()
    rows = []
    for name in mz.ALL_MODELS:
        s = M.summarize(y, oof[f"p_{name}"].to_numpy(), clusters, cfg, seed)
        s["model"] = name
        s["features"] = len(mz.FEATURE_SETS.get(name, []))
        rows.append(s)
    # B3 provider xG: evaluated on the same rows (coverage is complete here)
    if oof["statsbomb_xg"].notna().all():
        s = M.summarize(y, oof["statsbomb_xg"].to_numpy(), clusters, cfg, seed)
        s["model"], s["features"] = "B3", 1
        rows.append(s)
        b3_complete = True
    else:
        m = oof["statsbomb_xg"].notna().to_numpy()
        s = M.summarize(y[m], oof.loc[m, "statsbomb_xg"].to_numpy(), clusters[m], cfg, seed)
        s["model"], s["features"] = "B3", 1
        rows.append(s)
        b3_complete = False
    tab2 = pd.DataFrame(rows)[["model", "features", "n", "n_events", "goal_rate",
                               "log_loss", "log_loss_lo", "log_loss_hi",
                               "brier", "brier_lo", "brier_hi",
                               "auc", "auc_lo", "auc_hi", "accuracy",
                               "ece", "ece_eqcount", "cal_intercept", "cal_slope",
                               "murphy_rel", "murphy_res", "murphy_unc"]]
    tab2 = tab2.round(4)
    write_table(tab2, "tab2_internal_performance", "04_modeling/03_train_cv.py")
    log("\n" + tab2.to_string(index=False))

    # ---------------- paired model comparisons ------------------------------
    pairs = [("M1", "B2"), ("M2", "M1"), ("M1N", "M1"), ("M1C", "M1"),
             ("B2", "B1"), ("M1", "B0"), ("M1", "B3")]
    comp_rows = []
    for a, b in pairs:
        for stat_name, stat_fn in (("log_loss", M.log_loss), ("brier", M.brier)):
            r = M.paired_cluster_bootstrap(y, oof[f"p_{a}"].to_numpy(),
                                           oof[f"p_{b}"].to_numpy(), clusters,
                                           stat=stat_fn, n_reps=500, seed=seed)
            row = {"model_a": a, "model_b": b, "metric": stat_name,
                   "diff": round(r["diff"], 5), "lo": round(r["lo"], 5),
                   "hi": round(r["hi"], 5), "p_boot": round(r["p"], 4)}
            if stat_name == "log_loss":
                dl = delong_test(y, oof[f"p_{a}"].to_numpy(), oof[f"p_{b}"].to_numpy())
                row.update({"auc_a": round(dl["auc_a"], 4), "auc_b": round(dl["auc_b"], 4),
                            "delong_z": round(dl["z"], 3), "delong_p": round(dl["p"], 4)})
            comp_rows.append(row)
    tab2b = pd.DataFrame(comp_rows)
    write_table(tab2b, "tab2b_model_comparisons", "04_modeling/03_train_cv.py")
    log("\n" + tab2b.to_string(index=False))

    # ---------------- per-competition internal metrics (transfer baseline) --
    by_comp = []
    for key, g in oof.groupby("competition_key"):
        if len(g) < 100:
            continue
        idx = g.index.to_numpy()
        for name in ["B1", "B2", "M1", "M1N", "M1C", "M2", "B3"]:
            p = g[f"p_{name}"].to_numpy() if name != "B3" else g["statsbomb_xg"].to_numpy()
            d = M.murphy_decomposition(g["is_goal"], p, cfg["metrics"]["calibration_bins"])
            by_comp.append({
                "competition_key": key, "model": name, "n": len(g),
                "goal_rate": float(g["is_goal"].mean()),
                "log_loss": M.log_loss(g["is_goal"], p),
                "brier": M.brier(g["is_goal"], p),
                "auc": M.auc(g["is_goal"], p),
                "ece": M.ece_equal_width(g["is_goal"], p, cfg["metrics"]["calibration_bins"]),
                "cal_slope": M.calibration_slope_intercept(g["is_goal"], p)[1],
                "murphy_rel": d["rel"], "murphy_res": d["res"], "murphy_unc": d["unc"],
                "murphy_brier_binned": d["brier_binned"],
                "_y": g["is_goal"].to_numpy(), "_p": p, "_idx": idx,
            })
    tabS1 = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                          for r in by_comp]).round(4)
    write_table(tabS1, "tabS1_internal_by_competition", "04_modeling/03_train_cv.py")

    # ---------------- style-confound test -----------------------------------
    # Does the path gain survive when the model can memorise competition and team
    # identity? If it shrinks a lot, part of the gain is "which league is this".
    fe_rows = []
    base = mz.FEATURE_SETS["M1"]
    specs = [
        ("M1", oof["p_M1"].to_numpy()),
        ("M1+competition_FE", mz.oof_with_fe(df, base, y, cfg["cv"]["outer_folds"],
                                             seed, C=1.0, include_team=False)),
        ("M1+competition+team_FE", mz.oof_with_fe(df, base, y, cfg["cv"]["outer_folds"],
                                                  seed, C=1.0, include_team=True)),
        ("B2", oof["p_B2"].to_numpy()),
    ]
    for label, p in specs:
        fe_rows.append({"spec": label,
                        "log_loss": round(M.log_loss(y, p), 4),
                        "brier": round(M.brier(y, p), 4),
                        "auc": round(M.auc(y, p), 4)})
    tabS2 = pd.DataFrame(fe_rows)
    write_table(tabS2, "tabS2_style_confound", "04_modeling/03_train_cv.py")
    log("\n" + tabS2.to_string(index=False))

    summary = {
        "n_shots": int(len(df)), "n_matches": int(df.match_id.nunique()),
        "goal_rate": float(y.mean()),
        "b3_coverage": float(oof["statsbomb_xg"].notna().mean()),
        "frozen_params": frozen,
        "runtime_sec": round(time.time() - t0, 1),
        "seed": seed,
    }
    (RESULTS / "internal_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    log(f"finished in {summary['runtime_sec']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
