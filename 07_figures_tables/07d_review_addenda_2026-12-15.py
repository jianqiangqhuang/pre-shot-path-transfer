"""Review-response addenda (2026-12-15) for the two external review documents.

S17  Sample screening flow and per-competition retention (matches 03_features rules).
S18  Recalibration AUC decomposition: within-fold AUC vs target-merged AUC
     (Platt is strictly monotone; the pooled drop comes from per-fold mappings).
S19  Expected-composition stratified subsampling: source pool fixed to all women's
     competitions except the target; per-competition quotas keep the expected mix
     proportional while n varies (frozen hyperparameters plus equal-C settings).
S19b Per-draw, per-competition composition audit for S19 (realised vs pool shares).
S20  Hyperparameter sensitivity: M1 rerun with C=1.0 (the other candidate mode)
     across all transfer tasks.

Outputs are written with write_table so every number has a provenance side-car.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "00_core"))
import metrics as M  # noqa: E402
import model_zoo as mz  # noqa: E402
from paths import TABLES, write_table  # noqa: E402

SEED = 20261212
SCRIPT = "07_figures_tables/07d_review_addenda_2026-12-15.py"


# --------------------------------------------------------------------------- S17
def screening_flow(df_all: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for comp, g in df_all.groupby("competition_key"):
        main = g[g["is_open_play"] == 1]
        rows.append({
            "competition_key": comp,
            "n_matches": int(main["match_id"].nunique()),
            "total_shots": int(len(g)),
            "excluded_set_piece": int((g["is_set_piece"] == 1).sum()),
            "excluded_penalty": int((g["is_penalty"] == 1).sum()),
            "main_shots": int(len(main)),
            "goals_main": int(main["is_goal"].sum()),
            "retention_rate": round(len(main) / len(g), 4),
        })
    out = pd.DataFrame(rows).sort_values("competition_key").reset_index(drop=True)
    total = {
        "competition_key": "ALL",
        "n_matches": int(df_all["match_id"].nunique()),
        "total_shots": int(len(df_all)),
        "excluded_set_piece": int((df_all["is_set_piece"] == 1).sum()),
        "excluded_penalty": int((df_all["is_penalty"] == 1).sum()),
        "main_shots": int((df_all["is_open_play"] == 1).sum()),
        "goals_main": int(df_all.loc[df_all["is_open_play"] == 1, "is_goal"].sum()),
        "retention_rate": round((df_all["is_open_play"] == 1).mean(), 4),
    }
    return pd.concat([out, pd.DataFrame([total])], ignore_index=True)


# --------------------------------------------------------------------------- S18
def platt_fit(p, y):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(lp.reshape(-1, 1), y)
    return lambda q: lr.predict_proba(
        np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    )[:, 1]


def isotonic_fit(p, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p, y)
    eps = 1.0 / (2.0 * max(len(p), 1))

    def apply(q):
        return np.clip(iso.predict(q), eps, 1 - eps)

    return apply


def recalibration_auc(tp: pd.DataFrame) -> pd.DataFrame:
    tgts = tp[tp.block == "LOO"]["target"].unique()
    rows = []
    for target in tgts:
        for model in ["B2", "M1"]:
            sub = tp[(tp.block == "LOO") & (tp.target == target) & (tp.model == model)]
            if len(sub) < 200 or sub["is_goal"].nunique() < 2:
                continue
            y = sub["is_goal"].to_numpy()
            p = sub["p"].to_numpy()
            matches = sub["match_id"].unique()
            for rep in range(3):
                rng = np.random.default_rng(SEED + 1000 * rep)
                folds = np.array_split(rng.permutation(matches), 5)
                for method, fit_fn in (("none", None), ("platt", platt_fit),
                                       ("isotonic", isotonic_fit)):
                    if fit_fn is None:
                        p_new = p
                    else:
                        p_new = np.empty(len(sub))
                        for fold in folds:
                            te = sub["match_id"].isin(set(fold)).to_numpy()
                            tr = ~te
                            if tr.sum() < 50 or y[tr].min() == y[tr].max():
                                p_new[te] = p[te]
                            else:
                                p_new[te] = fit_fn(p[tr], y[tr])(p[te])
                    # target-merged AUC (same as table 5) and within-fold weighted AUC
                    auc_target = M.auc(y, p_new)
                    fold_auc, fold_n = [], []
                    for fold in folds:
                        te = sub["match_id"].isin(set(fold)).to_numpy()
                        if len(set(y[te])) > 1:
                            fold_auc.append(M.auc(y[te], p_new[te]))
                            fold_n.append(int(te.sum()))
                    auc_within = float(np.average(fold_auc, weights=fold_n))
                    rows.append({"target": target, "model": model, "method": method,
                                 "rep": rep, "auc_target_merged": auc_target,
                                 "auc_within_fold": auc_within})
    d = pd.DataFrame(rows)
    agg = (d.groupby(["model", "method"])
             .agg(auc_target_merged=("auc_target_merged", "mean"),
                  auc_within_fold=("auc_within_fold", "mean"),
                  n_targets=("target", "nunique"), n_repeats=("rep", "nunique"))
             .reset_index())
    return agg.round(4)


# --------------------------------------------------------------------------- S19
def fixed_composition_subsample():
    """Stratified source-size sweep on the women's pool (T4 diagnosis).

    Procedure per draw (seed = SEED + 1000*n + r, r = 0..reps-1, independent of C):
      quota_c = floor(n * pool_share_c) drawn without replacement inside each
      competition; if sum(quota) < n, the remainder is drawn uniformly from the
      not-yet-chosen shots of the whole pool.  Quotas keep the *expected*
      competition mix proportional to the source pool; the realised draw still
      fluctuates slightly (recorded in S19b, one row per draw x competition).

    Three regularisation settings are run on the same draws:
      frozen_B2_0.3_M1_3.0 : frozen transfer hyperparameters (mode of pooled CV)
      equal_C_1.0, equal_C_3.0 : both models share the same C (earlier diagnostics)

    Returns (summary table, per-draw composition audit table).
    """
    cfg = mz.load_config()
    df = mz.load_shots("open_play", cfg)
    target = df[df.competition_key == "WomensWorldCup_2023"]
    pool = df[(df.gender == "female") &
              (df.competition_key != "WomensWorldCup_2023")].reset_index(drop=True)
    y = target["is_goal"].to_numpy()
    cols_m1 = mz.FEATURE_SETS["M1"]
    cols_b2 = mz.FEATURE_SETS["B2"]
    comps = sorted(pool.competition_key.unique())
    groups = {c: pool.index[pool.competition_key == c].to_numpy() for c in comps}
    props = {c: len(idx) / len(pool) for c, idx in groups.items()}
    Xte_m1 = target[cols_m1].astype("float32").to_numpy()
    Xte_b2 = target[cols_b2].astype("float32").to_numpy()

    def fit_pred(train, cols, model, C, Xte):
        est = mz.make_estimator(model, {"C": C}, SEED)
        est.fit(train[cols].astype("float32").to_numpy(), train["is_goal"].to_numpy())
        return est.predict_proba(Xte)[:, 1]

    def sampled_index(n, rng):
        parts = []
        for c in comps:
            idx = groups[c]
            k = int(np.floor(n * props[c]))
            if k > 0:
                parts.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
        chosen = np.concatenate(parts) if parts else np.array([], dtype=int)
        if len(chosen) < n:
            rest = np.setdiff1d(pool.index.to_numpy(), chosen)
            chosen = np.concatenate([chosen, rng.choice(rest, size=n - len(chosen),
                                                        replace=False)])
        return chosen

    settings = [("frozen_B2_0.3_M1_3.0", 0.3, 3.0),
                ("equal_C_1.0", 1.0, 1.0),
                ("equal_C_3.0", 3.0, 3.0)]
    sizes = [400, 800, 1500, 3000, 6000, len(pool)]
    rows, comp_rows = [], []
    for n in sizes:
        reps = 30 if n < len(pool) else 1
        chosen_all, devs = [], []
        for r in range(reps):
            rng = np.random.default_rng(SEED + 1000 * n + r)
            chosen = sampled_index(n, rng)
            chosen_all.append(chosen)
            cnt = pool.loc[chosen, "competition_key"].value_counts()
            dmax = 0.0
            for c in comps:
                nd = int(cnt.get(c, 0))
                act = nd / n
                dev = act - props[c]
                dmax = max(dmax, abs(dev))
                comp_rows.append({
                    "n_train": n, "rep": r + 1, "competition_key": c,
                    "quota_floor": int(np.floor(n * props[c])),
                    "expected_prop": round(props[c], 4),
                    "n_drawn": nd, "actual_prop": round(act, 4),
                    "dev_pp": round(dev * 100, 2),
                })
            devs.append(dmax)
        for name, cb2, cm1 in settings:
            gains = []
            for chosen in chosen_all:
                src = pool.loc[chosen]
                p_m1 = fit_pred(src, cols_m1, "M1", cm1, Xte_m1)
                p_b2 = fit_pred(src, cols_b2, "B2", cb2, Xte_b2)
                gains.append(M.log_loss(y, p_b2) - M.log_loss(y, p_m1))
            arr = np.asarray(gains)
            rows.append({
                "setting": name, "C_B2": cb2, "C_M1": cm1,
                "n_train": n, "n_reps": reps,
                "gain_mean": round(float(arr.mean()), 5),
                "gain_median": round(float(np.median(arr)), 5),
                "gain_sd": round(float(arr.std(ddof=1)), 5) if reps > 1 else np.nan,
                "gain_p025": round(float(np.percentile(arr, 2.5)), 5),
                "gain_p975": round(float(np.percentile(arr, 97.5)), 5),
                "comp_maxdev_mean_pp": round(float(np.mean(devs)) * 100, 3),
                "comp_maxdev_max_pp": round(float(np.max(devs)) * 100, 3),
            })
        print(f"  S19 n={n} done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(comp_rows)


# --------------------------------------------------------------------------- S20
def hyperparameter_sensitivity() -> pd.DataFrame:
    cfg = mz.load_config()
    df = mz.load_shots("open_play", cfg)
    frozen = pd.read_parquet(ROOT / "05_transfer" / "results" / "transfer_metrics.parquet")
    frozen = frozen[frozen.model.isin(["B2", "M1"])]
    old_ll = frozen.pivot_table(index=["block", "target"], columns="model",
                                values="log_loss").reset_index()
    comps = list(df["competition_key"].unique())
    men_1516 = ["LaLiga_2015_16", "PremierLeague_2015_16", "SerieA_2015_16", "Ligue1_2015_16"]
    men_1516 = [c for c in men_1516 if c in comps]
    men_all = sorted(df.loc[df.gender == "male", "competition_key"].unique())
    women_all = sorted(df.loc[df.gender == "female", "competition_key"].unique())
    tasks = []
    for t in comps:
        tasks.append(("LOO", t, df[df.competition_key != t], df[df.competition_key == t]))
    for t in men_1516:
        tasks.append(("T1", t, df[df.competition_key.isin(men_1516) &
                                  (df.competition_key != t)], df[df.competition_key == t]))
    for t in [c for c in men_all if c not in men_1516]:
        tasks.append(("T2", t, df[df.competition_key.isin(men_1516)],
                      df[df.competition_key == t]))
    tasks.append(("T3", "WOMEN_POOLED", df[df.competition_key.isin(men_all)],
                  df[df.gender == "female"]))
    tasks.append(("T3", "MEN_POOLED", df[df.competition_key.isin(women_all)],
                  df[df.gender == "male"]))
    tasks.append(("T4", "WomensWorldCup_2023",
                  df[df.competition_key.isin(["WomensWorldCup_2019"])],
                  df[df.competition_key == "WomensWorldCup_2023"]))
    rows = []
    for block, target, train, test in tasks:
        if len(test) < 100 or len(train) < 500:
            continue
        y = test["is_goal"].to_numpy().astype(int)
        est = mz.make_estimator("M1", {"C": 1.0}, SEED)
        est.fit(mz.design_matrix(train, "M1"), train["is_goal"].to_numpy())
        p = est.predict_proba(mz.design_matrix(test, "M1"))[:, 1]
        rows.append({"block": block, "target": target,
                     "n_train": int(len(train)), "n_test": int(len(test)),
                     "ll_M1_C1": M.log_loss(y, p)})
    new = pd.DataFrame(rows)
    m = old_ll.merge(new, on=["block", "target"])
    m["gain_path_frozen"] = (m["B2"] - m["M1"]).round(5)
    m["gain_path_C1"] = (m["B2"] - m["ll_M1_C1"]).round(5)
    m["diff_C1_minus_frozen"] = (m["gain_path_C1"] - m["gain_path_frozen"]).round(5)

    internal = pd.read_csv(TABLES / "tabS1_internal_by_competition.csv")
    oof = pd.read_parquet(ROOT / "04_modeling" / "results" / "oof_predictions.parquet")
    pooled = {}
    for g in ("male", "female"):
        sub = oof[oof["gender"] == g]
        pooled[g] = {mod: M.log_loss(sub["is_goal"], sub[f"p_{mod}"])
                     for mod in ("B1", "B2", "M1")}

    def denom(row):
        if row["block"] == "T3":
            g = "female" if row["target"] == "WOMEN_POOLED" else "male"
            return pooled[g]["B2"] - pooled[g]["M1"]
        r = internal[(internal.competition_key == row["target"]) &
                     (internal.model.isin(["B1", "B2", "M1"]))]
        if r.empty:
            return np.nan
        v = r.set_index("model")["log_loss"]
        if not {"B2", "M1"} <= set(v.index):
            return np.nan
        return float(v["B2"] - v["M1"])

    m["gain_path_int"] = m.apply(denom, axis=1).round(5)
    m["retention_path_frozen"] = np.where(m["gain_path_int"].abs() >= 0.002,
                                          (m["gain_path_frozen"] / m["gain_path_int"]).round(4),
                                          np.nan)
    m["retention_path_C1"] = np.where(m["gain_path_int"].abs() >= 0.002,
                                      (m["gain_path_C1"] / m["gain_path_int"]).round(4),
                                      np.nan)
    keep = ["block", "target", "n_train", "n_test", "gain_path_int",
            "gain_path_frozen", "gain_path_C1", "diff_C1_minus_frozen",
            "retention_path_frozen", "retention_path_C1"]
    order = {"LOO": 0, "T1": 1, "T2": 2, "T3": 3, "T4": 4}
    out = m[keep].copy()
    out["_o"] = out["block"].map(order)
    return out.sort_values(["_o", "target"]).drop(columns="_o").reset_index(drop=True)


def main() -> int:
    cfg = mz.load_config()
    df_all = pd.read_parquet(ROOT / "02_data" / "interim" / "features.parquet")
    s17 = screening_flow(df_all)
    write_table(s17, "tabS17_screening_flow", SCRIPT)
    print("S17 rows", len(s17))

    tp = pd.read_parquet(ROOT / "05_transfer" / "results" / "transfer_predictions.parquet")
    s18 = recalibration_auc(tp)
    write_table(s18, "tabS18_recalibration_auc", SCRIPT)
    print(s18.to_string(index=False))

    s19, s19b = fixed_composition_subsample()
    write_table(s19, "tabS19_fixed_composition_subsample", SCRIPT)
    write_table(s19b, "tabS19b_subsample_composition", SCRIPT)
    print(s19.to_string(index=False))
    print("S19b rows", len(s19b))

    s20 = hyperparameter_sensitivity()
    write_table(s20, "tabS20_hyperparam_sensitivity", SCRIPT)
    print(s20.head(8).to_string(index=False))
    print("S20 rows", len(s20))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
