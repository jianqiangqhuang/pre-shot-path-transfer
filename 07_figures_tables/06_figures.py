"""All manuscript figures, generated from saved tables/predictions only.

fig1_decision      decision-curve net benefit
fig2_retention     gain retention: position vs path, per target competition
fig3_shift         covariate shift vs performance degradation
fig4_reliability   internal vs external reliability curves
fig5_ablation      block ablation / gain attribution
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "00_core"))
import metrics as M  # noqa: E402
import plotting as P  # noqa: E402
from paths import MODEL_DIR, TABLES  # noqa: E402

P.setup()


def reliability_points(y, p, bins=10):
    """10 equal-WIDTH bins on [0, 1], empty bins skipped (matches the ECE binning)."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    xs, ys, ns = [], [], []
    for b in range(bins):
        m = idx == b
        if m.any():
            xs.append(p[m].mean())
            ys.append(y[m].mean())
            ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def fig_reliability():
    oof = pd.read_parquet(MODEL_DIR / "results" / "oof_predictions.parquet")
    tp = pd.read_parquet(ROOT / "05_transfer" / "results" / "transfer_predictions.parquet")
    loo = tp[tp.block == "LOO"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    models = ["B1", "B2", "M1", "B3"]
    for ax, title in zip(axes, ["Internal (grouped CV)", "External (leave-one-competition-out)"]):
        ax.plot([0, 1], [0, 1], ls="--", c="k", lw=0.8, label="perfect calibration")
        for m in models:
            if title.startswith("Internal"):
                y = oof["is_goal"].to_numpy()
                p = (oof["statsbomb_xg"] if m == "B3" else oof[f"p_{m}"]).to_numpy()
            else:
                sub = loo[loo.model == m]
                if sub.empty:
                    continue
                y, p = sub["is_goal"].to_numpy(), sub["p"].to_numpy()
            xs, ys, _ = reliability_points(np.asarray(y, float), M._clip(p))
            ax.plot(xs, ys, marker="o", ms=3, lw=1.2, color=P.PALETTE[m],
                    label=f"{m} (ECE={M.ece_equal_width(y, p):.3f})")
        ax.set_xlim(0, 0.65)
        ax.set_ylim(0, 0.65)
        ax.set_xlabel("Predicted goal probability")
        ax.set_title(title)
    axes[0].set_ylabel("Observed goal frequency")
    axes[0].legend(loc="upper left", fontsize=7)
    axes[1].legend(loc="upper left", fontsize=7)
    return P.save(fig, "fig4_reliability")


def fig_ablation():
    abl = pd.read_csv(TABLES / "tab6_ablation.csv")
    order = ["minus_path_struct", "minus_last_pass", "minus_rhythm",
             "only_path_struct", "only_last_pass", "only_rhythm",
             "placebo_permuted_path"]
    evals = ["internal_cv", "T1::LaLiga_2015_16", "T2::WorldCup_2022",
             "T3::women_from_men"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    width = 0.8 / len(evals)
    for i, ev in enumerate(evals):
        sub = abl[abl["eval"] == ("internal_cv" if ev == "internal_cv" else "transfer")]
        sub = sub[sub.target == ("ALL" if ev == "internal_cv" else ev)]
        base = sub.loc[sub.setting == "M1_full", "log_loss"]
        if base.empty:
            continue
        base = float(base.iloc[0])
        vals = [float(sub.loc[sub.setting == s, "log_loss"].iloc[0]) - base
                if (sub.setting == s).any() else np.nan for s in order]
        ax.bar(np.arange(len(order)) + (i - (len(evals) - 1) / 2) * width, vals,
               width=width, label=ev.replace("::", " → "))
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([s.replace("_", " ") for s in order], rotation=30, ha="right")
    ax.set_ylabel("Δ log loss vs full M1\n(positive = worse)")
    ax.legend(ncol=2, fontsize=7, loc="lower left")
    return P.save(fig, "fig5_ablation")


def fig_decision():
    dca = pd.read_csv(TABLES / "fig3_dca_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, curves, title in (
        (axes[0], ["internal_B2", "internal_M1", "internal_B3", "internal_B0",
                   "treat_all", "treat_none"], "Internal"),
        (axes[1], ["B2", "M1", "M2", "treat_all", "treat_none"], "External (LOO pooled)"),
    ):
        for c in curves:
            sub = dca[dca.curve == c]
            if sub.empty:
                continue
            key = c.split("_")[-1]
            color = P.PALETTE.get(key, "#666666")
            ls = "--" if c.startswith("treat") else "-"
            ax.plot(sub.threshold, sub.net_benefit, ls=ls, lw=1.3, color=color,
                    label=c.replace("internal_", ""))
        ax.set_xlabel("Threshold probability $p_t$")
        ax.set_title(title)
        ax.set_ylim(-0.02, 0.12)
    axes[0].set_ylabel("Net benefit")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    return P.save(fig, "fig1_decision")


def fig_retention():
    path = TABLES / "tab3d_block_gain_retention.csv"
    tab = pd.read_csv(path if path.exists() else TABLES / "tab3c_gain_retention.csv")
    tab = tab.dropna(subset=["retention_path", "retention_position"])
    tab = tab.sort_values("retention_path")
    lo = -0.35
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    y = np.arange(len(tab))
    pos = tab["retention_position"].to_numpy()
    pth = tab["retention_path"].to_numpy()
    ax.barh(y - 0.2, np.clip(pos, lo, None), height=0.38, color="#4f7cac",
            label="position features (B1→B2)")
    ax.barh(y + 0.2, np.clip(pth, lo, None), height=0.38, color="#2e7d32",
            label="path features (B2→M1)")
    for i, (a, b) in enumerate(zip(pos, pth)):
        if a < lo:  # ratio too extreme to draw: annotate the true value
            ax.text(lo + 0.03, i - 0.2, f"{a:.1f}", va="center", fontsize=6.5,
                    color="white", fontweight="bold")
        if b < lo:
            ax.text(lo + 0.03, i + 0.2, f"{b:.1f}", va="center", fontsize=6.5,
                    color="white", fontweight="bold")
    ax.axvline(0, c="k", lw=0.8)
    ax.axvline(1, c="k", lw=0.8, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.block}  {r.target}" for r in tab.itertuples()], fontsize=7)
    ax.set_xlabel("Gain retention: external Δlog loss / internal Δlog loss\n"
                  "(1 = fully transferable, <0 = negative transfer; bars clipped at "
                  f"{lo:.2f} with true value printed)")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_xlim(lo, 1.45)
    return P.save(fig, "fig2_retention")


def fig_shift():
    sh = pd.read_csv(ROOT / "05_transfer" / "results" / "covariate_shift_full.csv")
    frames = []
    ret_path = TABLES / "tab3d_block_gain_retention.csv"
    if ret_path.exists():
        frames.append(pd.read_csv(ret_path)[["block", "target", "degradation_M1"]]
                      .rename(columns={"degradation_M1": "degradation_total"}))
    tab3c = pd.read_csv(TABLES / "tab3c_gain_retention.csv")
    loo_deg = tab3c[["target", "degradation_total"]].copy()
    loo_deg["block"] = "LOO"
    frames.append(loo_deg[["block", "target", "degradation_total"]])
    deg = pd.concat(frames).drop_duplicates(["block", "target"])
    m = sh.merge(deg, on=["block", "target"], how="inner")
    if m.empty:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    colors = {"LOO": "#4f7cac", "T1": "#2e7d32", "T2": "#c44e52", "T3": "#7b5aa6",
              "T4": "#f4a259"}
    for blk, g in m.groupby("block"):
        ax.scatter(g["domain_auc_delta"], g["degradation_total"],
                   s=32, color=colors.get(blk, "#888888"), label=blk, alpha=0.85)
    ax.axhline(0, c="k", lw=0.6)
    ax.set_xlabel("Extra distribution shift attributable to path features\n"
                  "(Δ domain-classifier AUC)")
    ax.set_ylabel("Performance degradation (Δ log loss)")
    ax.legend(fontsize=7, title="transfer block", title_fontsize=7)
    return P.save(fig, "fig3_shift")


def main() -> int:
    outs = []
    for fn in (fig_reliability, fig_ablation, fig_decision, fig_retention, fig_shift):
        try:
            outs.append(fn())
            print(f"ok {fn.__name__}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {fn.__name__}: {exc}", flush=True)
    print("figures:", [str(p) for p in outs if p])
    return 0


if __name__ == "__main__":
    sys.exit(main())
