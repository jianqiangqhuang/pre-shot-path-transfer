"""Supplementary Table S26: hyperparameters selected in each outer fold of the
pooled nested cross-validation, plus the frozen modal combination used by the
transfer experiments (added 2026-12-16 after the v5 review reports asked for the
per-fold selections behind the M2 tuple).

Source: 04_modeling/results/hyperparameters_frozen.json (per-fold records and
frozen_params written by 04_modeling/03_train_cv.py). No re-fitting.

Output
------
07_figures_tables/tables/tabS26_hyperparameter_folds.csv (+ provenance)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "00_core"))
from paths import MODEL_DIR, write_table  # noqa: E402

src = json.loads((MODEL_DIR / "results" / "hyperparameters_frozen.json")
                 .read_text(encoding="utf-8"))
frozen = src["frozen_params"]
rows = []
order = ["B0", "B1", "B2", "M1", "M1N", "M1C", "M2"]
for model in order:
    for rec in src["per_fold"][model]:
        p = rec["params"]
        flat = ", ".join(f"{k}={v}" for k, v in sorted(p.items())) or "(none)"
        rows.append({"model": model, "outer_fold": rec["fold"],
                     "selected_params": flat,
                     "is_frozen_combination": bool(p == frozen.get(model, {}))})
    rows.append({"model": model, "outer_fold": "frozen",
                 "selected_params": ", ".join(
                     f"{k}={v}" for k, v in sorted(frozen.get(model, {}).items())) or "(none)",
                 "is_frozen_combination": True})
tab = pd.DataFrame(rows)
write_table(tab, "tabS26_hyperparameter_folds",
            "07_figures_tables/07f_hyperparameter_folds_2026-12-16.py")
print(tab.to_string(index=False))
