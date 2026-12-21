#!/usr/bin/env bash
# Full reproduction pipeline. Run from the project root:  bash run_all.sh
# Every step writes its tables under 07_figures_tables/tables/ with a side-car
# .provenance.json; logs go to 09_logs/ (some scripts log themselves, the
# stdout-only steps are redirected there).
# Raw data are NOT redistributed: P0 downloads the frozen subset from
# hudl/open-data (resumable; existing non-empty files are skipped).
# Step-by-step inputs/outputs: see REPRODUCE.md.

set -euo pipefail
# Override the interpreter with PY=/path/to/python bash run_all.sh
PY="${PY:-python3}"
command -v "$PY" >/dev/null 2>&1 || { echo "Python not found: $PY (set PY=/path/to/python)" >&2; exit 1; }
mkdir -p 09_logs

echo "== P0 download frozen raw data (skipped for files already present) =="
"$PY" 02_data/download_data.py --stage all

echo "== P1 inventory =="
"$PY" 02_data/00_inventory.py

echo "== P2 event reconstruction =="
"$PY" 03_features/01_build_events.py --workers 8

echo "== P3 features + leakage assertions =="
"$PY" 03_features/02_features.py

echo "== P4 internal nested grouped CV =="
"$PY" 04_modeling/03_train_cv.py

echo "== P5 external validation =="
"$PY" 05_transfer/04_transfer.py

echo "== P5b within-competition baseline =="
"$PY" 05_transfer/04b_within_competition.py

echo "== P6 calibration / accounting / ablation =="
"$PY" 06_calibration/05_calibration.py

echo "== P7 robustness =="
"$PY" 07_figures_tables/07_robustness.py

echo "== P7b source-size sweep and H2 effect size (tables S14, S15) =="
"$PY" 07_figures_tables/07b_review_addenda.py > 09_logs/07b_review_addenda.log 2>&1

echo "== P7c ECE aggregation sensitivity (table S16) =="
"$PY" 07_figures_tables/07c_ece_aggregation.py > 09_logs/07c_ece_aggregation.log 2>&1

echo "== P7d screening, recalibration AUC, S19, S19b, S20 (tables S17-S20, S19b) =="
"$PY" 07_figures_tables/07d_review_addenda_2026-12-15.py > 09_logs/07d_review_addenda.log 2>&1

echo "== P7e final-pass split ablation (table S25, added after v5 review) =="
"$PY" 07_figures_tables/07e_finalpass_split_2026-12-16.py > 09_logs/07e_finalpass_split_stdout.log 2>&1

echo "== P7f per-fold hyperparameter selections (table S26, added after v5 review) =="
"$PY" 07_figures_tables/07f_hyperparameter_folds_2026-12-16.py > 09_logs/07f_hyperparameter_folds.log 2>&1

echo "== P8 figures =="
"$PY" 07_figures_tables/06_figures.py > 09_logs/06_figures.log 2>&1

echo "all stages finished"
