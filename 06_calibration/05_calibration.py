"""Calibration, recalibration and gain attribution.

Three analyses:
1. Within-target recalibration: split the target competition's matches into
   A (fit the recalibrator) and B (evaluate only), repeated 5 times. Platt and
   isotonic are both reported, never selected on B.
2. Accounting: Murphy decomposition inside vs outside, so that
   dBS = dREL - dRES + dUNC is auditable against the direct Brier difference.
3. Ablation: drop or keep single feature blocks, internally and on three
   representative transfer targets, plus a permuted-path placebo.

Outputs
-------
06_calibration/results/recalibration.parquet
07_figures_tables/tables/tab5_recalibration.csv
07_figures_tables/tables/tab5b_accounting.csv
07_figures_tables/tables/tab6_ablation.csv
07_figures_tables/tables/fig3_dca_curve.csv
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "00_core"))
import metrics as M  # noqa: E402
import model_zoo as mz  # noqa: E402
from paths import LOGS, MODEL_DIR, TABLES, write_table  # noqa: E402

warnings.filterwarnings("ignore")
RESULTS = ROOT / "06_calibration" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
LOG = LOGS / "05_calibration.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def platt_fit(p, y):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(lp.reshape(-1, 1), y)
    return lambda q: lr.predict_proba(
        np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    )[:, 1]


def isotonic_fit(p, y):
    """Isotonic recalibration clipped to the Laplace-style range 1/(2n, 1-1/(2n)).

    Unclipped isotonic maps whole regions to exactly 0 or 1; a single goal in a
    supposedly zero region then costs ~13 nats and dominates the mean log loss.
    The clip is part of the recalibration procedure and is applied to all
    methods identically.
    """
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p, y)
    eps = 1.0 / (2.0 * max(len(p), 1))

    def apply(q):
        return np.clip(iso.predict(q), eps, 1 - eps)

    return apply


def score_bundle(y, p, cfg) -> dict:
    inter, slope = M.calibration_slope_intercept(y, p)
    d = M.murphy_decomposition(y, p, cfg["metrics"]["calibration_bins"])
    return {
        "log_loss": M.log_loss(y, p), "brier": M.brier(y, p), "auc": M.auc(y, p),
        "ece": M.ece_equal_width(y, p, cfg["metrics"]["calibration_bins"]),
        "cal_slope": slope, "cal_intercept": inter,
        "rel": d["rel"], "res": d["res"], "unc": d["unc"],
    }


def recalibration_analysis(tp: pd.DataFrame, cfg: dict, seed: int,
                           n_splits: int = 5, n_repeats: int = 3) -> pd.DataFrame:
    """Cross-fitted within-target recalibration.

    For every target competition the matches are split into ``n_splits`` folds;
    the recalibrator is fitted on the other folds and applied to the held-out
    fold, so every target shot receives a prediction from a calibrator that
    never saw its match. The whole partition is repeated ``n_repeats`` times
    with different random splits. No target information enters model training.
    """
    rows = []
    tgts = tp[tp.block == "LOO"]["target"].unique()
    for target in tgts:
        for model in ["B2", "M1", "M2"]:
            sub = tp[(tp.block == "LOO") & (tp.target == target) & (tp.model == model)]
            if len(sub) < 200 or sub["is_goal"].nunique() < 2:
                continue
            y = sub["is_goal"].to_numpy()
            p = sub["p"].to_numpy()
            matches = sub["match_id"].unique()
            for rep in range(n_repeats):
                rng = np.random.default_rng(seed + 1000 * rep)
                folds = np.array_split(rng.permutation(matches), n_splits)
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
                                continue
                            p_new[te] = fit_fn(p[tr], y[tr])(p[te])
                    s = score_bundle(y, p_new, cfg)
                    rows.append({"target": target, "model": model, "method": method,
                                 "rep": rep, "n_eval": len(sub), **s})
    return pd.DataFrame(rows)


def ablation_sets() -> dict[str, list[str]]:
    b2 = mz.FEATURE_SETS["B2"]
    blocks = mz.BLOCK
    full = mz.FEATURE_SETS["M1"]
    sets = {"B2": b2, "M1_full": full, "M1N_full": mz.FEATURE_SETS["M1N"],
            "M1C_full": mz.FEATURE_SETS["M1C"]}
    for blk in ("path_struct", "last_pass", "rhythm"):
        sets[f"minus_{blk}"] = [c for c in full if c not in set(blocks[blk])]
        sets[f"only_{blk}"] = b2 + blocks[blk]
    return sets


def oof_custom(df, y, cols, params, n_splits, seed) -> np.ndarray:
    X = df[cols].astype("float32").to_numpy()
    groups = df["match_id"].to_numpy()
    oof = np.full(len(df), np.nan)
    for tr, te in mz.outer_splitter(n_splits, seed).split(X, y, groups):
        est = mz.make_estimator("M1", params, seed)
        est.fit(X[tr], y[tr])
        oof[te] = est.predict_proba(X[te])[:, 1]
    return oof


def transfer_custom(train, test, cols, params, seed) -> np.ndarray:
    Xtr, Xte = train[cols].astype("float32").to_numpy(), test[cols].astype("float32").to_numpy()
    est = mz.make_estimator("M1", params, seed)
    est.fit(Xtr, train["is_goal"].to_numpy())
    return est.predict_proba(Xte)[:, 1]


def ablation_analysis(df, y, cfg, frozen, seed) -> pd.DataFrame:
    sets = ablation_sets()
    rows = []
    params = frozen.get("M1", {})
    # internal single-level CV with frozen hyperparameters
    for label, cols in sets.items():
        p = oof_custom(df, y, cols, params, cfg["cv"]["outer_folds"], seed)
        rows.append({"setting": label, "eval": "internal_cv", "target": "ALL",
                     "n_features": len(cols), "log_loss": M.log_loss(y, p),
                     "brier": M.brier(y, p), "auc": M.auc(y, p),
                     "ece": M.ece_equal_width(y, p, cfg["metrics"]["calibration_bins"])})
    # placebo: permuted path features inside each competition
    rng = np.random.default_rng(seed)
    df_perm = df.copy()
    path_cols = [c for c in mz.FEATURE_SETS["M1"] if c not in set(mz.FEATURE_SETS["B2"])]
    for _, idx in df_perm.groupby("competition_key").indices.items():
        for c in path_cols:
            df_perm.loc[idx, c] = rng.permutation(df_perm.loc[idx, c].to_numpy())
    p = oof_custom(df_perm, y, mz.FEATURE_SETS["M1"], params,
                   cfg["cv"]["outer_folds"], seed)
    rows.append({"setting": "placebo_permuted_path", "eval": "internal_cv", "target": "ALL",
                 "n_features": len(mz.FEATURE_SETS["M1"]), "log_loss": M.log_loss(y, p),
                 "brier": M.brier(y, p), "auc": M.auc(y, p),
                 "ece": M.ece_equal_width(y, p, cfg["metrics"]["calibration_bins"])})

    # three representative transfer targets
    men_1516 = ["LaLiga_2015_16", "PremierLeague_2015_16", "SerieA_2015_16", "Ligue1_2015_16"]
    men_1516 = [c for c in men_1516 if c in set(df.competition_key)]
    men_all = sorted(df.loc[df.gender == "male", "competition_key"].unique())
    tasks = {
        "T1::LaLiga_2015_16": (df[df.competition_key.isin(men_1516) &
                                  (df.competition_key != "LaLiga_2015_16")],
                               df[df.competition_key == "LaLiga_2015_16"]),
        "T2::WorldCup_2022": (df[df.competition_key.isin(men_1516)],
                              df[df.competition_key == "WorldCup_2022"]),
        "T3::women_from_men": (df[df.competition_key.isin(men_all)],
                               df[df.gender == "female"]),
    }
    for task, (train, test) in tasks.items():
        if len(test) < 100:
            continue
        for label, cols in sets.items():
            p = transfer_custom(train, test, cols, params, seed)
            yt = test["is_goal"].to_numpy()
            rows.append({"setting": label, "eval": "transfer", "target": task,
                         "n_features": len(cols), "log_loss": M.log_loss(yt, p),
                         "brier": M.brier(yt, p), "auc": M.auc(yt, p),
                         "ece": M.ece_equal_width(yt, p, cfg["metrics"]["calibration_bins"])})
    return pd.DataFrame(rows)


def accounting_table(tp, cfg) -> pd.DataFrame:
    internal = pd.read_csv(TABLES / "tabS1_internal_by_competition.csv")
    loo = tp[tp.block == "LOO"]
    rows = []
    for target in sorted(loo.target.unique()):
        for model in ["B2", "M1"]:
            sub = loo[(loo.target == target) & (loo.model == model)]
            if len(sub) < 100:
                continue
            y = sub["is_goal"].to_numpy()
            p = sub["p"].to_numpy()
            d_ext = M.murphy_decomposition(y, p, cfg["metrics"]["calibration_bins"])
            int_row = internal[(internal.competition_key == target) &
                               (internal.model == model)]
            if int_row.empty:
                continue
            int_row = int_row.iloc[0]
            bs_int_binned = (int_row["murphy_rel"] - int_row["murphy_res"]
                             + int_row["murphy_unc"])
            rows.append({
                "target": target, "model": model,
                "bs_internal_raw": round(int_row["brier"], 4),
                "bs_internal_binned": round(bs_int_binned, 4),
                "bs_external_raw": round(d_ext["brier_direct"], 4),
                "bs_external_binned": round(d_ext["brier_binned"], 4),
                "d_bs_binned": round(d_ext["brier_binned"] - bs_int_binned, 4),
                "d_rel": round(d_ext["rel"] - int_row["murphy_rel"], 4),
                "d_res": round(d_ext["res"] - int_row["murphy_res"], 4),
                "d_unc": round(d_ext["unc"] - int_row["murphy_unc"], 4),
                "check_residual": round((d_ext["brier_binned"] - bs_int_binned)
                                        - ((d_ext["rel"] - int_row["murphy_rel"])
                                           - (d_ext["res"] - int_row["murphy_res"])
                                           + (d_ext["unc"] - int_row["murphy_unc"])), 8),
                "rel_share_of_dbs": round((d_ext["rel"] - int_row["murphy_rel"])
                                          / (d_ext["brier_binned"] - bs_int_binned), 4)
                if (d_ext["brier_binned"] - bs_int_binned) != 0 else np.nan,
            })
    return pd.DataFrame(rows)


def dca_curve(tp, cfg) -> pd.DataFrame:
    grid = M.threshold_grid(cfg)
    rows = []
    loo = tp[tp.block == "LOO"]
    for model in ["B2", "M1", "M2"]:
        sub = loo[loo.model == model]
        y, p = sub["is_goal"].to_numpy(), sub["p"].to_numpy()
        nb = M.net_benefit(y, p, grid)
        for t, v in zip(grid, nb):
            rows.append({"curve": model, "threshold": t, "net_benefit": v})
    # provider xG on the same pooled rows
    oof = pd.read_parquet(MODEL_DIR / "results" / "oof_predictions.parquet")
    grid_int = grid
    y = oof["is_goal"].to_numpy()
    for curve, p in (("internal_B2", oof["p_B2"].to_numpy()),
                     ("internal_M1", oof["p_M1"].to_numpy()),
                     ("internal_B3", oof["statsbomb_xg"].to_numpy()),
                     ("internal_B0", oof["p_B0"].to_numpy())):
        for t, v in zip(grid_int, M.net_benefit(y, p, grid_int)):
            rows.append({"curve": curve, "threshold": t, "net_benefit": v})
    base = y.mean()
    for t in grid:
        rows.append({"curve": "treat_all", "threshold": t,
                     "net_benefit": base - (1 - base) * t / (1 - t)})
        rows.append({"curve": "treat_none", "threshold": t, "net_benefit": 0.0})
    return pd.DataFrame(rows)


def main() -> int:
    t0 = time.time()
    cfg = mz.load_config()
    seed = cfg["seeds"]["master"]
    frozen = json.loads((MODEL_DIR / "results" / "hyperparameters_frozen.json")
                        .read_text(encoding="utf-8"))["frozen_params"]
    tp = pd.read_parquet(ROOT / "05_transfer" / "results" / "transfer_predictions.parquet")

    rec = recalibration_analysis(tp, cfg, seed)
    rec.to_parquet(RESULTS / "recalibration.parquet", index=False)
    log(f"recalibration rows={len(rec)}")

    agg = (rec.groupby(["model", "method"])
              .agg(log_loss=("log_loss", "mean"), brier=("brier", "mean"),
                   auc=("auc", "mean"), ece=("ece", "mean"),
                   cal_slope=("cal_slope", "mean"), n=("n_eval", "sum"))
              .reset_index())
    tab5 = agg.round(4)
    write_table(tab5, "tab5_recalibration", "06_calibration/05_calibration.py")
    log("\n" + tab5.to_string(index=False))

    per_target = (rec.groupby(["target", "model", "method"])
                    .agg(log_loss=("log_loss", "mean"), ece=("ece", "mean"),
                         cal_slope=("cal_slope", "mean"), auc=("auc", "mean"))
                    .reset_index().round(4))
    write_table(per_target, "tab5c_recalibration_by_target",
                "06_calibration/05_calibration.py")

    acc = accounting_table(tp, cfg)
    write_table(acc, "tab5b_accounting", "06_calibration/05_calibration.py")
    log("\n" + acc.head(20).to_string(index=False))

    df = mz.load_shots("open_play", cfg)
    y = df["is_goal"].to_numpy().astype(int)
    abl = ablation_analysis(df, y, cfg, frozen, seed).round(4)
    write_table(abl, "tab6_ablation", "06_calibration/05_calibration.py")
    log("\n" + abl.to_string(index=False))

    dca = dca_curve(tp, cfg)
    write_table(dca.round(5), "fig3_dca_curve", "06_calibration/05_calibration.py")

    log(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
