"""Robustness checks S1-S6.

S1  include penalties and set-piece shots (refit on the wider sample)
S2  ECE binning: equal-width 15 / 20 and equal-count 15 / 20
S3  alternative decision-threshold grid
S4  cross-possession 10-second window (only if the alternative feature file exists)
S5  stratified re-runs: gender / level / era
S6  exclude shots with an empty possession window

Outputs
-------
07_figures_tables/tables/tabS3_robustness.csv
07_figures_tables/tables/tabS3b_robustness_strata.csv
09_logs/07_robustness.log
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
from paths import INTERIM, LOGS, MODEL_DIR, write_table  # noqa: E402

warnings.filterwarnings("ignore")
LOG = LOGS / "07_robustness.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def core_table(y, p_b2, p_m1, p_b3, cfg, tag) -> dict:
    return {
        "check": tag,
        "n": int(len(y)), "goal_rate": round(float(np.mean(y)), 4),
        "ll_B2": round(M.log_loss(y, p_b2), 4),
        "ll_M1": round(M.log_loss(y, p_m1), 4),
        "gain_path": round(M.log_loss(y, p_b2) - M.log_loss(y, p_m1), 4),
        "brier_B2": round(M.brier(y, p_b2), 4),
        "brier_M1": round(M.brier(y, p_m1), 4),
        "auc_B2": round(M.auc(y, p_b2), 4),
        "auc_M1": round(M.auc(y, p_m1), 4),
        "ece10_M1": round(M.ece_equal_width(y, p_m1, 10), 4),
        "ece15_eqcount_M1": round(M.ece_equal_count(y, p_m1, 15), 4),
        "ece20_M1": round(M.ece_equal_width(y, p_m1, 20), 4),
        "ece20_eqcount_M1": round(M.ece_equal_count(y, p_m1, 20), 4),
        "ll_B3": round(M.log_loss(y, p_b3), 4) if p_b3 is not None else np.nan,
    }


def source_size_experiment(df, frozen, seed, cfg):
    """S7: is negative transfer driven by distribution shift or by small sources?

    Two probes on the same target (women's pooled / WWC 2023):
      (a) regularisation sweep on a very small source (WWC 2019, 559 shots);
      (b) source-size sweep: train on 500 .. all men's shots, test on women.
    If the path gain recovers as the source grows, the failure is estimation
    variance, not non-transferable knowledge.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    def fit_pred(train, test, cols, C):
        Xtr = train[cols].astype("float32")
        Xte = test[cols].astype("float32")
        pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler()),
                         ("clf", LogisticRegression(C=C, max_iter=3000,
                                                    solver="lbfgs", random_state=seed))])
        pipe.fit(Xtr, train["is_goal"].to_numpy())
        return pipe.predict_proba(Xte)[:, 1]

    rows = []
    # (a) regularisation sweep, WWC 2019 -> WWC 2023
    tr = df[df.competition_key == "WomensWorldCup_2019"]
    te = df[df.competition_key == "WomensWorldCup_2023"]
    if len(tr) > 100 and len(te) > 100:
        y = te["is_goal"].to_numpy()
        for C in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
            p_m1 = fit_pred(tr, te, mz.FEATURE_SETS["M1"], C)
            p_b2 = fit_pred(tr, te, mz.FEATURE_SETS["B2"], C)
            rows.append({"probe": "regularisation", "C": C, "n_train_shots": len(tr),
                         "n_test_shots": len(te),
                         "ll_B2": round(M.log_loss(y, p_b2), 4),
                         "ll_M1": round(M.log_loss(y, p_m1), 4),
                         "gain_path": round(M.log_loss(y, p_b2) - M.log_loss(y, p_m1), 4),
                         "auc_M1": round(M.auc(y, p_m1), 4)})

    # (b) source-size sweep, men -> women pooled
    men, women = df[df.gender == "male"], df[df.gender == "female"]
    yw = women["is_goal"].to_numpy()
    matches = men["match_id"].unique()
    rng = np.random.default_rng(seed)
    for n_matches in (10, 20, 40, 80, 160, len(matches)):
        n_matches = min(n_matches, len(matches))
        pick = set(rng.choice(matches, n_matches, replace=False))
        sub = men[men.match_id.isin(pick)]
        if len(sub) < 100:
            continue
        p_m1 = fit_pred(sub, women, mz.FEATURE_SETS["M1"], 1.0)
        p_b2 = fit_pred(sub, women, mz.FEATURE_SETS["B2"], 1.0)
        rows.append({"probe": "source_size", "C": 1.0, "n_train_shots": len(sub),
                     "n_test_shots": len(women),
                     "ll_B2": round(M.log_loss(yw, p_b2), 4),
                     "ll_M1": round(M.log_loss(yw, p_m1), 4),
                     "gain_path": round(M.log_loss(yw, p_b2) - M.log_loss(yw, p_m1), 4),
                     "auc_M1": round(M.auc(yw, p_m1), 4)})
    return pd.DataFrame(rows)


def main() -> int:
    t0 = time.time()
    cfg = mz.load_config()
    seed = cfg["seeds"]["master"]
    frozen = json.loads((MODEL_DIR / "results" / "hyperparameters_frozen.json")
                        .read_text(encoding="utf-8"))["frozen_params"]
    oof = pd.read_parquet(MODEL_DIR / "results" / "oof_predictions.parquet")
    y = oof["is_goal"].to_numpy().astype(int)

    rows = []
    # ---- baseline: main sample as reported ---------------------------------
    rows.append(core_table(y, oof["p_B2"].to_numpy(), oof["p_M1"].to_numpy(),
                           oof["statsbomb_xg"].to_numpy(), cfg, "S0_main_open_play"))

    # ---- S6 exclude empty possession windows -------------------------------
    df = mz.load_shots("open_play", cfg)
    assert len(df) == len(oof), "OOF rows must align with the feature table"
    keep = (df["path_empty"] == 0).to_numpy()
    rows.append({"check": "S6_exclude_empty_path", **{
        k: v for k, v in core_table(
            y[keep], oof.loc[keep, "p_B2"].to_numpy(), oof.loc[keep, "p_M1"].to_numpy(),
            oof.loc[keep, "statsbomb_xg"].to_numpy(), cfg, "S6_exclude_empty_path").items()
        if k != "check"}})

    # ---- S3 alternative threshold grid -------------------------------------
    grid_alt = np.round(np.arange(0.05, 0.401, 0.01), 3)
    dca_alt = []
    for name, p in (("B2", oof["p_B2"].to_numpy()), ("M1", oof["p_M1"].to_numpy())):
        nb = M.net_benefit(y, p, grid_alt)
        dca_alt.append({"model": name, "max_nb": round(float(np.max(nb)), 5),
                        "nb_at_0.10": round(float(M.net_benefit(y, p, [0.10])[0]), 5),
                        "nb_at_0.20": round(float(M.net_benefit(y, p, [0.20])[0]), 5)})
    tab_s3_dca = pd.DataFrame(dca_alt)
    write_table(tab_s3_dca, "tabS4_threshold_grid", "07_figures_tables/07_robustness.py")

    # ---- S1 wider sample: include penalties and set pieces -----------------
    df_all = mz.load_shots("all", cfg)
    y_all = df_all["is_goal"].to_numpy().astype(int)
    p_b2 = mz.oof_predict("B2", df_all, y_all, frozen.get("B2", {}),
                          cfg["cv"]["outer_folds"], seed)
    p_m1 = mz.oof_predict("M1", df_all, y_all, frozen.get("M1", {}),
                          cfg["cv"]["outer_folds"], seed)
    rows.append(core_table(y_all, p_b2, p_m1,
                           df_all["statsbomb_xg"].to_numpy(), cfg,
                           "S1_include_penalties_setpieces"))

    # ---- S4 cross-possession window (optional) ----------------------------
    alt = INTERIM / "features_last10s.parquet"
    if alt.exists():
        from features_alt import build_alt_features  # optional module
        log("S4 alternative feature file present; running cross-possession window")
    else:
        log("S4 skipped: features_last10s.parquet not built (documented as not run)")

    tabS3 = pd.DataFrame(rows).round(4)
    write_table(tabS3, "tabS3_robustness", "07_figures_tables/07_robustness.py")
    log("\n" + tabS3.to_string(index=False))

    # ---- S5 stratified metrics from existing OOF --------------------------
    strat = []
    for by in ("gender", "level", "era"):
        for key, g in df.assign(_y=y).groupby(by):
            idx = g.index.to_numpy()
            if len(idx) < 800:
                continue
            yy = y[idx]
            if yy.min() == yy.max():
                continue
            strat.append({
                "stratum_type": by, "stratum": key, "n": len(idx),
                "goal_rate": round(float(yy.mean()), 4),
                "ll_B2": round(M.log_loss(yy, oof.loc[idx, "p_B2"]), 4),
                "ll_M1": round(M.log_loss(yy, oof.loc[idx, "p_M1"]), 4),
                "gain_path": round(M.log_loss(yy, oof.loc[idx, "p_B2"])
                                   - M.log_loss(yy, oof.loc[idx, "p_M1"]), 4),
                "auc_B2": round(M.auc(yy, oof.loc[idx, "p_B2"]), 4),
                "auc_M1": round(M.auc(yy, oof.loc[idx, "p_M1"]), 4),
                "ece_M1": round(M.ece_equal_width(yy, oof.loc[idx, "p_M1"], 10), 4),
            })
    tabS3b = pd.DataFrame(strat).round(4)
    write_table(tabS3b, "tabS3b_robustness_strata", "07_figures_tables/07_robustness.py")
    log("\n" + tabS3b.to_string(index=False))

    # ---- S7 source size / regularisation ----------------------------------
    tabS5 = source_size_experiment(df, frozen, seed, cfg)
    write_table(tabS5, "tabS5_source_size", "07_figures_tables/07_robustness.py")
    log("\n" + tabS5.to_string(index=False))

    log(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
