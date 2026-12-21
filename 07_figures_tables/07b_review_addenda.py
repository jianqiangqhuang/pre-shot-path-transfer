"""Review addenda (2026-12-13): two analyses added in response to the internal review.

S8  aligned source-size sweep for T4. The original S7 probe grew a *men's* source
    while the task under diagnosis (WWC2019 -> WWC2023) is women-to-women, so source
    size and domain distance moved together. This probe grows the source *inside the
    women's pool only*, holding the target and the direction of transfer fixed.

S9  effect size and minimum detectable asymmetry for H2. The sign test on 19 targets
    has almost no power; the verdict has to rest on the size of the per-target
    retention difference, so report its distribution and a between-target interval.

Outputs: tabS8_t4_aligned_source_size.csv, tabS9_h2_effect_size.csv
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
import model_zoo as mz  # noqa: E402
from paths import TABLES, write_table  # noqa: E402

SEED = 20261212
N_BOOT = 20000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- S6
def aligned_sweep() -> pd.DataFrame:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    cfg = mz.load_config()
    df = mz.load_shots("open_play", cfg)
    target = df[df.competition_key == "WomensWorldCup_2023"]
    pool = df[(df.gender == "female") &
              (df.competition_key != "WomensWorldCup_2023")].copy()
    wwc19 = pool[pool.competition_key == "WomensWorldCup_2019"]
    rest = pool[pool.competition_key != "WomensWorldCup_2019"]
    y = target["is_goal"].to_numpy()
    log(f"S8 target n={len(target)}, women's pool excl. target n={len(pool)}")

    def fit_pred(train: pd.DataFrame, cols: list[str]) -> np.ndarray:
        pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler()),
                         ("clf", LogisticRegression(C=1.0, max_iter=4000,
                                                    solver="lbfgs", random_state=SEED))])
        pipe.fit(train[cols].astype("float32"), train["is_goal"].to_numpy())
        return pipe.predict_proba(target[cols].astype("float32"))[:, 1]

    order = rest.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    sizes = [len(wwc19), 900, 1300, 1900, 2800, 4200, 6200, 9000, len(pool)]
    rows = []
    for n in sizes:
        add = max(0, n - len(wwc19))
        src = pd.concat([wwc19, order.iloc[:add]], ignore_index=True) if add else wwc19
        p_m1 = fit_pred(src, mz.FEATURE_SETS["M1"])
        p_b2 = fit_pred(src, mz.FEATURE_SETS["B2"])
        ll_m1, ll_b2 = M.log_loss(y, p_m1), M.log_loss(y, p_b2)
        rows.append({"probe": "S8_aligned_women_source_size", "C": 1.0,
                     "n_train_shots": len(src),
                     "n_train_matches": int(src["match_id"].nunique()),
                     "n_test_shots": len(target),
                     "ll_B2": round(ll_b2, 4), "ll_M1": round(ll_m1, 4),
                     "gain_path": round(ll_b2 - ll_m1, 5),
                     "auc_M1": round(M.auc(y, p_m1), 4)})
        log(f"S8 n_src={len(src):6d} gain={ll_b2 - ll_m1:+.5f}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- S7
def h2_effect_size() -> pd.DataFrame:
    c = pd.read_csv(TABLES / "tab3c_gain_retention.csv")
    d = (c["retention_path"] - c["retention_position"]).dropna().to_numpy()
    rng = np.random.default_rng(SEED)
    boots = np.array([np.median(rng.choice(d, len(d), replace=True))
                      for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    from scipy import stats
    need = next(k for k in range(len(d) // 2, len(d) + 1)
                if stats.binomtest(k, len(d), 0.5).pvalue < 0.05)
    return pd.DataFrame([{
        "n_pairs": len(d),
        "median_diff": round(float(np.median(d)), 4),
        "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4),
        "iqr_lo": round(float(np.percentile(d, 25)), 4),
        "iqr_hi": round(float(np.percentile(d, 75)), 4),
        "n_pos": int((d > 0).sum()), "n_neg": int((d < 0).sum()),
        "median_abs_diff": round(float(np.median(np.abs(d))), 4),
        "sign_test_min_concordant": need,
        "n_boot": N_BOOT,
        "note": "between-target percentile bootstrap; unit = competition (not match)",
    }])


def main() -> int:
    out6 = aligned_sweep()
    write_table(out6, "tabS8_t4_aligned_source_size", "07_figures_tables/07b_review_addenda.py")
    print(out6.to_string(index=False))
    out7 = h2_effect_size()
    write_table(out7, "tabS9_h2_effect_size", "07_figures_tables/07b_review_addenda.py")
    print(out7.T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
