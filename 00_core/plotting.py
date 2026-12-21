"""Journal-style matplotlib defaults and a save helper.

All figures are written at 300 dpi into 07_figures_tables/figures.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import FIGURES  # noqa: E402

PALETTE = {
    "B1": "#8c8c8c", "B2": "#4f7cac", "B3": "#c44e52", "B0": "#bdbdbd",
    "M1": "#2e7d32", "M2": "#f4a259", "M1N": "#7b5aa6", "M1C": "#1b998b",
    "treat_all": "#444444", "treat_none": "#999999",
}


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "font.family": "DejaVu Sans",
    })


def save(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    return path
