"""External validation: leave-one-competition-out, cross-era, cross-gender.

Design:
    T1  same-era cross-league   : 4 men's 2015/16 leagues, LOO inside the block
    T2  cross-era / cross-level : 2015/16 men's block -> later men's competitions
    T3  cross-gender            : all men -> women, all women -> men
    T4  cross-era within women  : WWC 2019 -> WWC 2023
    LOO all-competition         : 19 targets, trained on the other 18

Hyperparameters are frozen from the internal pooled CV (04_modeling/results/
hyperparameters_frozen.json). The target competition never takes part in the
transfer-model parameter fitting; however, it did contribute to the pooled CV
that selected the shared hyperparameters (documented in the manuscript, §4.5;
sensitivity at C=1.0 in tabS20_hyperparam_sensitivity.csv).

Outputs
-------
05_transfer/results/transfer_predictions.parquet
05_transfer/results/transfer_tasks.json
07_figures_tables/tables/tab3_transfer_loo.csv
07_figures_tables/tables/tab3b_transfer_blocks.csv
07_figures_tables/tables/tab3c_gain_retention.csv
07_figures_tables/tables/tab4_covariate_shift.csv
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
from stats_utils import domain_auc, ks_statistic, smd  # noqa: E402

warnings.filterwarnings("ignore")
RESULTS = ROOT / "05_transfer" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
LOG = LOGS / "04_transfer.log"
MODELS = ["B1", "B2", "M1", "M2"]
# ratios are only reported when the internal gain they divide is materially non-zero
MIN_GAIN_FOR_RATIO = 0.002


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, name: str,
                params: dict, seed: int) -> np.ndarray:
    Xtr = mz.design_matrix(train, name)
    Xte = mz.design_matrix(test, name)
    est = mz.make_estimator(name, params, seed)
    est.fit(Xtr, train["is_goal"].to_numpy())
    return est.predict_proba(Xte)[:, 1]


def evaluate_task(task: dict, train: pd.DataFrame, test: pd.DataFrame,
                  frozen: dict, cfg: dict, seed: int) -> list[dict]:
    rows = []
    y = test["is_goal"].to_numpy().astype(int)
    clusters = test["match_id"].to_numpy()
    for name in MODELS:
        p = fit_predict(train, test, name, frozen.get(name, {}), seed)
        s = M.summarize(y, p, clusters, cfg, seed)
        d = M.murphy_decomposition(y, p, cfg["metrics"]["calibration_bins"])
        rows.append({"task_id": task["task_id"], "block": task["block"],
                     "target": task["target"], "model": name,
                     "n_train": len(train), "n_test": len(test),
                     "n_matches_test": test["match_id"].nunique(),
                     "goal_rate_train": float(train["is_goal"].mean()),
                     **{k: v for k, v in s.items() if k not in ("n", "n_events", "goal_rate")},
                     **{f"murphy2_{k}": v for k, v in d.items()}})
    # B3: provider xG, never trained, evaluated on the same target rows
    if test["statsbomb_xg"].notna().all():
        p = test["statsbomb_xg"].to_numpy()
        s = M.summarize(y, p, clusters, cfg, seed)
        d = M.murphy_decomposition(y, p, cfg["metrics"]["calibration_bins"])
        rows.append({"task_id": task["task_id"], "block": task["block"],
                     "target": task["target"], "model": "B3",
                     "n_train": len(train), "n_test": len(test),
                     "n_matches_test": test["match_id"].nunique(),
                     "goal_rate_train": float(train["is_goal"].mean()),
                     **{k: v for k, v in s.items() if k not in ("n", "n_events", "goal_rate")},
                     **{f"murphy2_{k}": v for k, v in d.items()}})
    return rows


def shift_profile(train: pd.DataFrame, test: pd.DataFrame, cfg: dict,
                  seed: int) -> dict:
    feats = {b: [c for c in cols if c in train.columns]
             for b, cols in mz.BLOCK.items()}
    out = {}
    for block, cols in feats.items():
        smds, kss = [], []
        for c in cols:
            v = smd(train[c].to_numpy(), test[c].to_numpy())
            k = ks_statistic(train[c].to_numpy(), test[c].to_numpy())
            out[f"smd_{block}__{c}"] = round(v, 4)
            out[f"ks_{block}__{c}"] = round(k, 4)
            if np.isfinite(v):
                smds.append(abs(v))
            if np.isfinite(k):
                kss.append(k)
        out[f"smd_absmedian_{block}"] = round(float(np.median(smds)) if smds else np.nan, 4)
        out[f"ks_mean_{block}"] = round(float(np.mean(kss)) if kss else np.nan, 4)

    pos_cols = mz.FEATURE_SETS["B2"]
    path_cols = mz.FEATURE_SETS["M1"]
    groups = np.r_[train["match_id"].to_numpy(), test["match_id"].to_numpy()]
    out["domain_auc_position"] = round(
        domain_auc(train[pos_cols].to_numpy(), test[pos_cols].to_numpy(), groups, seed), 4)
    out["domain_auc_position_path"] = round(
        domain_auc(train[path_cols].to_numpy(), test[path_cols].to_numpy(), groups, seed), 4)
    out["domain_auc_delta"] = round(
        out["domain_auc_position_path"] - out["domain_auc_position"], 4)
    base = out["domain_auc_position"]
    if base > 0:
        out["path_shift_share"] = round(
            (out["domain_auc_position_path"] - base) / base, 4)
    return out


def main() -> int:
    t0 = time.time()
    cfg = mz.load_config()
    seed = cfg["seeds"]["master"]
    df = mz.load_shots("open_play", cfg)
    frozen = json.loads((MODEL_DIR / "results" / "hyperparameters_frozen.json")
                        .read_text(encoding="utf-8"))["frozen_params"]
    log(f"shots={len(df)} competitions={df.competition_key.nunique()} params={frozen}")

    comps = list(df["competition_key"].unique())
    men_1516 = ["LaLiga_2015_16", "PremierLeague_2015_16", "SerieA_2015_16", "Ligue1_2015_16"]
    men_1516 = [c for c in men_1516 if c in comps]
    men_all = sorted(df.loc[df.gender == "male", "competition_key"].unique())
    women_all = sorted(df.loc[df.gender == "female", "competition_key"].unique())

    tasks: list[dict] = []
    for target in comps:  # T-LOO
        tasks.append({"task_id": f"LOO::{target}", "block": "LOO", "target": target,
                      "train_rule": ("complement", [target])})
    for target in men_1516:  # T1 same-era cross-league
        tasks.append({"task_id": f"T1::{target}", "block": "T1", "target": target,
                      "train_rule": ("members", men_1516)})
    for target in [c for c in men_all if c not in men_1516]:  # T2 cross-era/level
        tasks.append({"task_id": f"T2::{target}", "block": "T2", "target": target,
                      "train_rule": ("members", men_1516)})
    tasks.append({"task_id": "T3::women_from_men", "block": "T3",
                  "target": "WOMEN_POOLED", "train_rule": ("members", men_all)})
    tasks.append({"task_id": "T3::men_from_women", "block": "T3",
                  "target": "MEN_POOLED", "train_rule": ("members", women_all)})
    tasks.append({"task_id": "T4::WomensWorldCup_2023", "block": "T4",
                  "target": "WomensWorldCup_2023",
                  "train_rule": ("members", ["WomensWorldCup_2019"])})

    rows, shifts, preds = [], [], []
    for i, task in enumerate(tasks, 1):
        rule, members = task["train_rule"]
        if rule == "complement":
            train = df[df.competition_key != task["target"]]
            test = df[df.competition_key == task["target"]]
        else:
            train = df[df.competition_key.isin(members)]
            # A target that is itself a member of the block (T1: four same-era
            # leagues, three train and one test) must be held out of its own
            # training set. Without this line T1 trains on the target league and
            # every T1 number is a within-league fit masquerading as transfer.
            if task["target"] in set(members):
                train = train[train.competition_key != task["target"]]
            if task["target"] == "WOMEN_POOLED":
                test = df[df.gender == "female"]
            elif task["target"] == "MEN_POOLED":
                test = df[df.gender == "male"]
            else:
                test = df[df.competition_key == task["target"]]
        if len(test) < 100 or len(train) < 500:
            log(f"SKIP {task['task_id']} n_train={len(train)} n_test={len(test)}")
            continue
        # hard leakage guard: no match may sit on both sides of a transfer task
        leaked = set(train["match_id"]) & set(test["match_id"])
        assert not leaked, f"{task['task_id']}: {len(leaked)} matches in train and test"
        ts = time.time()
        rows.extend(evaluate_task(task, train, test, frozen, cfg, seed))
        if task["block"] in ("LOO", "T1", "T2", "T3", "T4"):
            sh = shift_profile(train, test, cfg, seed)
            sh.update({"task_id": task["task_id"], "block": task["block"],
                       "target": task["target"], "n_train": len(train),
                       "n_test": len(test)})
            shifts.append(sh)
        for name in MODELS:
            p = fit_predict(train, test, name, frozen.get(name, {}), seed)
            preds.append(pd.DataFrame({
                "task_id": task["task_id"], "block": task["block"],
                "target": task["target"], "model": name,
                "match_id": test["match_id"].to_numpy(),
                "competition_key": test["competition_key"].to_numpy(),
                "is_goal": test["is_goal"].to_numpy(), "p": p,
            }))
        if test["statsbomb_xg"].notna().all():
            preds.append(pd.DataFrame({
                "task_id": task["task_id"], "block": task["block"],
                "target": task["target"], "model": "B3",
                "match_id": test["match_id"].to_numpy(),
                "competition_key": test["competition_key"].to_numpy(),
                "is_goal": test["is_goal"].to_numpy(),
                "p": test["statsbomb_xg"].to_numpy(),
            }))
        log(f"{i}/{len(tasks)} {task['task_id']} n_train={len(train)} n_test={len(test)} "
            f"({time.time() - ts:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_parquet(RESULTS / "transfer_metrics.parquet", index=False)

    # ---------------- table 3: LOO performance ------------------------------
    loo = res[res.block == "LOO"].copy()
    piv = loo.pivot_table(index=["target"], columns="model",
                          values=["log_loss", "brier", "auc"])
    piv.columns = [f"{m}_{k}" for k, m in piv.columns]
    meta = loo.groupby("target").agg(n_test=("n_test", "first"),
                                     n_matches=("n_matches_test", "first"),
                                     goal_rate=("goal_rate_train", "first")).reset_index()
    tab3 = meta.merge(piv.reset_index(), on="target")
    tab3 = tab3.round(4).sort_values("target")
    write_table(tab3, "tab3_transfer_loo", "05_transfer/04_transfer.py")

    # ---------------- table 3b: block summaries -----------------------------
    blocks = res.groupby(["block", "target", "model"]).agg(
        log_loss=("log_loss", "mean"), brier=("brier", "mean"), auc=("auc", "mean"),
        ece=("ece", "mean"), cal_slope=("cal_slope", "mean"),
        n_test=("n_test", "first")).reset_index()
    write_table(blocks.round(4), "tab3b_transfer_blocks", "05_transfer/04_transfer.py")

    # ---------------- gain retention (H2) -----------------------------------
    internal = pd.read_csv(TABLES / "tabS1_internal_by_competition.csv")
    retain = []
    for target in comps:
        ext = loo[loo.target == target].set_index("model")["log_loss"]
        intn = internal[internal.competition_key == target].set_index("model")["log_loss"]
        if not {"B1", "B2", "M1"} <= set(ext.index) or not {"B1", "B2", "M1"} <= set(intn.index):
            continue
        g_pos_int = intn["B1"] - intn["B2"]
        g_path_int = intn["B2"] - intn["M1"]
        g_pos_ext = ext["B1"] - ext["B2"]
        g_path_ext = ext["B2"] - ext["M1"]
        retain.append({
            "target": target,
            "ll_int_B2": round(intn["B2"], 4), "ll_ext_B2": round(ext["B2"], 4),
            "ll_int_M1": round(intn["M1"], 4), "ll_ext_M1": round(ext["M1"], 4),
            "gain_position_int": round(g_pos_int, 4), "gain_position_ext": round(g_pos_ext, 4),
            "gain_path_int": round(g_path_int, 4), "gain_path_ext": round(g_path_ext, 4),
            "retention_position": (round(g_pos_ext / g_pos_int, 4)
                                   if abs(g_pos_int) >= MIN_GAIN_FOR_RATIO else np.nan),
            "retention_path": (round(g_path_ext / g_path_int, 4)
                               if abs(g_path_int) >= MIN_GAIN_FOR_RATIO else np.nan),
            "retention_position_reliable": bool(abs(g_pos_int) >= MIN_GAIN_FOR_RATIO),
            "retention_path_reliable": bool(abs(g_path_int) >= MIN_GAIN_FOR_RATIO),
            "degradation_total": round(ext["M1"] - intn["M1"], 4),
        })
    tab3c = pd.DataFrame(retain)
    write_table(tab3c, "tab3c_gain_retention", "05_transfer/04_transfer.py")
    log("\n" + tab3c.to_string(index=False))

    # ---- block-level gain retention (T1/T2/T3/T4) --------------------------
    oof = pd.read_parquet(MODEL_DIR / "results" / "oof_predictions.parquet")
    pooled = {}
    for g in ("male", "female"):
        sub = oof[oof["gender"] == g]
        pooled[g] = {m: M.log_loss(sub["is_goal"], sub[f"p_{m}"]) for m in ("B1", "B2", "M1")}
    block_rows = []
    for _, r in res[res.block.isin(["T1", "T2", "T3", "T4"])].iterrows():
        if r["block"] == "T3":
            g = "female" if r["target"] == "WOMEN_POOLED" else "male"
            intn = pooled[g]
        else:
            row = internal[(internal.competition_key == r["target"]) &
                           (internal.model.isin(["B1", "B2", "M1"]))]
            if row.empty:
                continue
            intn = row.set_index("model")["log_loss"].to_dict()
        if not {"B1", "B2", "M1"} <= set(intn):
            continue
        block_rows.append({
            "block": r["block"], "target": r["target"], "model": r["model"],
            "ll_ext": round(r["log_loss"], 4),
        })
    bt = pd.DataFrame(block_rows)
    if not bt.empty:
        wide = bt.pivot_table(index=["block", "target"], columns="model", values="ll_ext")
        wide = wide.reset_index()
        rows2 = []
        for _, r in wide.iterrows():
            if r["block"] == "T3":
                g = "female" if r["target"] == "WOMEN_POOLED" else "male"
                base = pooled[g]
            else:
                base_row = internal[(internal.competition_key == r["target"])]
                if base_row.empty:
                    continue
                base = base_row.set_index("model")["log_loss"].to_dict()
            gp_i, gp_e = base["B1"] - base["B2"], r["B1"] - r["B2"]
            gh_i, gh_e = base["B2"] - base["M1"], r["B2"] - r["M1"]
            rows2.append({"block": r["block"], "target": r["target"],
                          "gain_position_int": round(gp_i, 4), "gain_position_ext": round(gp_e, 4),
                          "gain_path_int": round(gh_i, 4), "gain_path_ext": round(gh_e, 4),
                          "retention_position": (round(gp_e / gp_i, 4)
                                                 if abs(gp_i) >= MIN_GAIN_FOR_RATIO else np.nan),
                          "retention_path": (round(gh_e / gh_i, 4)
                                             if abs(gh_i) >= MIN_GAIN_FOR_RATIO else np.nan),
                          "degradation_M1": round(r["M1"] - base["M1"], 4)})
        tab3d = pd.DataFrame(rows2)
        write_table(tab3d, "tab3d_block_gain_retention", "05_transfer/04_transfer.py")
        log("\n" + tab3d.to_string(index=False))

    # ---------------- table 4: covariate shift ------------------------------
    sh = pd.DataFrame(shifts)
    keep = (["task_id", "block", "target", "n_train", "n_test",
             "smd_absmedian_shot_geom", "smd_absmedian_path_struct",
             "smd_absmedian_last_pass", "smd_absmedian_rhythm", "smd_absmedian_context",
             "ks_mean_shot_geom", "ks_mean_path_struct", "ks_mean_last_pass",
             "ks_mean_rhythm", "domain_auc_position", "domain_auc_position_path",
             "domain_auc_delta", "path_shift_share"])
    tab4 = sh[[c for c in keep if c in sh.columns]].round(4)
    write_table(tab4, "tab4_covariate_shift", "05_transfer/04_transfer.py")
    sh.to_csv(RESULTS / "covariate_shift_full.csv", index=False)

    pd.concat(preds).to_parquet(RESULTS / "transfer_predictions.parquet", index=False)
    (RESULTS / "transfer_tasks.json").write_text(
        json.dumps({"tasks": [t["task_id"] for t in tasks], "models": MODELS,
                    "frozen_params": frozen,
                    "runtime_sec": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8")
    log(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
