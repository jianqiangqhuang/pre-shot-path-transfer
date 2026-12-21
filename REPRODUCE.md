# Reproduction guide

This document describes the layout of the code and data package, the order in which scripts are run, each step's inputs and outputs, how table numbers map to files, and the frozen configuration and random seeds. `README.md` gives the overview; this file is the reference for reproducing the results.

## 1. Directory layout

```
.
├── 00_core/                  # shared modules: model zoo, metrics, statistics, paths, table writer with provenance
├── 02_data/
│   ├── config_frozen.json    # frozen configuration (competition list, sample rules, seeds, folds, grids)
│   ├── download_data.py      # P0 download of the frozen subset (resumable, three mirrors, JSON check)
│   ├── 00_inventory.py       # P1 inventory
│   ├── data_source_log.md    # source, commit, licence and compliance record
│   └── raw/, interim/        # raw JSON (not distributed) and parsed intermediate tables
├── 03_features/
│   ├── 01_build_events.py    # P2 possession-window reconstruction
│   ├── 02_features.py        # P3 feature table and leakage assertions
│   ├── feature_blocks.json
│   └── feature_dictionary.md
├── 04_modeling/03_train_cv.py            # P4 internal nested match-grouped cross-validation
├── 05_transfer/
│   ├── 04_transfer.py                    # P5 leave-one-competition-out and T1-T4 transfer blocks
│   └── 04b_within_competition.py         # P5b within-competition baselines
├── 06_calibration/05_calibration.py      # P6 recalibration, Murphy decomposition, ablation, decision curves
├── 07_figures_tables/
│   ├── 07_robustness.py                  # P7 robustness checks (including source-size diagnostics)
│   ├── 07b_review_addenda.py             # P7b T4 source-size sweep, H2 effect sizes
│   ├── 07c_ece_aggregation.py            # P7c ECE aggregation sensitivity
│   ├── 07d_review_addenda_2026-12-15.py  # P7d screening flow, recalibrated AUC, S19/S19b, S20
│   ├── 07e_finalpass_split_2026-12-16.py # P7e final-pass block split ablation (Table S25)
│   ├── 07f_hyperparameter_folds_2026-12-16.py  # P7f per-fold hyperparameter selection (Table S26)
│   ├── 06_figures.py                     # P8 Figures 1-5
│   ├── tables/                           # all result tables (CSV) with .provenance.json side-cars
│   └── figures/                          # figure files (300 dpi PNG and PDF)
├── run_all.sh                # one-command pipeline
└── requirements.txt          # pinned versions
```

Directories `02_data/raw/`, `02_data/interim/`, the per-stage `results/` folders and `09_logs/` are created at run time and are not tracked.

## 2. Environment

- Python **3.13.14**; dependencies are pinned in `requirements.txt` (numpy 2.5.2, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.10.0, matplotlib 3.11.2, pyarrow 26.0.1).
- A single CPU is sufficient; the heaviest steps are P2 (event reconstruction) and the repeated model fitting in P4 and P5.
- `run_all.sh` defaults the interpreter variable `PY` to `python3`; override it with `PY=/path/to/python bash run_all.sh`.

## 3. Data acquisition (not distributed with the code)

- Source: `hudl/open-data`, retrieved on 2026-12-12 (UTC) at upstream commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb` (see `02_data/data_source_log.md`).
- Raw JSON files are not stored in the repository and are not redistributed (StatsBomb Public Data User Agreement); `02_data/raw/` is excluded by `.gitignore`. To reproduce, first run `python 02_data/download_data.py --stage all`. The script downloads `competitions.json`, `matches/` and `events/` for the 19 competitions and seasons listed in `config_frozen.json`, skips non-empty files that already exist, and parses every file as JSON to validate it.
- Parsed intermediate tables (`shots_paths.parquet`, `features.parquet`) are derived from raw events and are likewise not distributed.

## 4. Run order and inputs/outputs

Run `bash run_all.sh` from the repository root; it is equivalent to running the steps below in order.

| Step | Script | Main inputs | Main outputs (tables / files) |
|---|---|---|---|
| P0 | `02_data/download_data.py --stage all` | frozen configuration | `02_data/raw/**` |
| P1 | `02_data/00_inventory.py` | raw | `tab0_inventory.csv` |
| P2 | `03_features/01_build_events.py --workers 8` | raw | `interim/shots_paths.parquet`, `qa_sample_shots.txt` |
| P3 | `03_features/02_features.py` | `shots_paths` | `interim/features.parquet` (with leakage assertions) |
| P4 | `04_modeling/03_train_cv.py` | `features` | Table 1, Table 2, S1 (`tab2b`), S8 (`tabS1`), S9 (`tabS2`); `oof_predictions.parquet`, `hyperparameters_frozen.json` |
| P5 | `05_transfer/04_transfer.py` | `features`, frozen hyperparameters | Table 3, Table 4, S2 (`tab3b`), S3 (`tab3c`), S4 (`tab3d`); `transfer_metrics.parquet`, `transfer_predictions.parquet` |
| P5b | `05_transfer/04b_within_competition.py` | `features`, `transfer_metrics` | S5 (`tab3e`); `within_competition_cv.parquet` |
| P6 | `06_calibration/05_calibration.py` | `features`, out-of-fold and transfer predictions | Table 5, Table 6, S6 (`tab5b`), S7 (`tab5c`); `fig3_dca_curve.csv` |
| P7 | `07_figures_tables/07_robustness.py` | `features`, prediction caches | S10 (`tabS3`), S11 (`tabS3b`), S12 (`tabS4`), S13 (`tabS5`) |
| P7b | `07_figures_tables/07b_review_addenda.py` | `features`, `tab3c` | S14 (`tabS8_t4_aligned_source_size`), S15 (`tabS9_h2_effect_size`) |
| P7c | `07_figures_tables/07c_ece_aggregation.py` | `transfer_predictions` | S16 (`tabS10_ece_aggregation`) |
| P7d | `07_figures_tables/07d_review_addenda_2026-12-15.py` | `features`, `oof_predictions`, `transfer_*`, `tabS1` | S17 (`tabS17_screening_flow`), S18 (`tabS18_recalibration_auc`), S19 (`tabS19_fixed_composition_subsample`), S19b (`tabS19b_subsample_composition`), S20 (`tabS20_hyperparam_sensitivity`) |
| P7e | `07_figures_tables/07e_finalpass_split_2026-12-16.py` | `features`, frozen configuration | S25 (`tabS25_finalpass_split`); 7 variants refitted under nested match-grouped CV, 500 paired bootstrap draws |
| P7f | `07_figures_tables/07f_hyperparameter_folds_2026-12-16.py` | `hyperparameters_frozen.json` | S26 (`tabS26_hyperparameter_folds`); 7 models x 5 folds plus frozen row, no refitting |
| P8 | `07_figures_tables/06_figures.py` | result tables and prediction caches | Figures 1-5 (`fig1_decision` ... `fig5_ablation`, PNG and PDF) |

Notes:

- Every table is written by `00_core/paths.py::write_table`, which emits the CSV and a same-named `.provenance.json` (table name, script, timestamp, rows, columns). No value is entered by hand.
- Table numbers and file-name prefixes do not always coincide: **S14 is `tabS8_*`, S15 is `tabS9_*` and S16 is `tabS10_*`**. These reflect historical analysis codes kept in file names; all other tables map directly.
- The outputs of `07_robustness.py` and the `07b`-`07f` scripts are supplementary tables; they do not change any main-analysis number. The B2 and M1 rows of `07e` reproduce the main result (M1 Δ = -0.00900, 95% CI -0.01047 to -0.00716).
- Leakage guards at the end of `02_features.py` are `assert` statements: a violation stops the run.

## 5. Frozen configuration and random seeds

- `02_data/config_frozen.json` (version 1.0.0, frozen 2026-12-12) defines the 19 competitions and seasons, the main-sample rule (open play, excluding set plays and penalties), the group key `match_id`, seeds, metrics and bins, cross-validation folds, hyperparameter grids and download settings. Hyperparameter search takes place inside the training folds only.
- Master seed `20261212` (`seeds.master`); 5 outer folds and 5 inner folds; 1,000 bootstrap replicates (300 for AUC); the S15 effect-size interval uses 20,000 draws.
- Transfer experiments do not re-tune: they use the mode of the parameters selected in the outer folds of the pooled nested cross-validation (B1/B2 `C=0.3`, M1 `C=3`, and the frozen gradient-boosting parameters for M2), recorded in `04_modeling/results/hyperparameters_frozen.json`.
- S19/S19b: the source pool is fixed as the seven women's competitions other than the target (10,274 shots). For each draw size n, quotas are allocated proportionally to the pool and rounded down, drawn without replacement within quota, and any remainder filled at random from shots not yet drawn; n in {400, 800, 1,500, 3,000, 6,000} is repeated 30 times and n = 10,274 (the full pool) once, for 151 draws in total. Draw r uses seed `20261212 + 1000*n + r` (r = 0...29, independent of the regularisation setting, so the three settings share the same draws). The frozen parameters (B2 0.3, M1 3.0) form the primary setting, with both models at `C=1.0` and `C=3.0` as sensitivities. Per-draw, per-competition quotas, realised counts, shares and deviations are in S19b (7 competitions x 151 draws = 1,057 rows).
- S17-S20 are supplementary diagnostics generated on 2026-12-15 (S19/S19b were regenerated on 2026-12-16 after adding the frozen-parameter setting and per-draw composition records); they do not change the frozen parameters or the main-analysis numbers.
- S25-S26 are diagnostics added after the v5 round of internal review (2026-12-16) and a transcription table; they likewise leave the frozen parameters and main-analysis numbers unchanged. S25 uses the same outer `StratifiedGroupKFold(5, shuffle=True, random_state=20261212)` (grouped by `match_id`) and inner `GroupKFold(5)`, with the six-value `C` grid (`n_iter=10`), and refits 7 variants on all open-play non-penalty shots (n = 32,464): B2, B2 + last-pass flag, B2 + 7 spatial terms, B2 + 7 pass-type/contextual terms, B2 + both sets (14 terms), B2 + the full 15-term final-pass block, and M1 (39 terms). Δ log loss and 95% intervals are paired match-clustered bootstrap against B2 (500 draws). Before fitting, `07e` asserts that the `B2+S+C+F` feature set equals `B2` plus the 15-term `last_pass` block. Two conditional-increment columns were added to the `B2+S+C` row of S25 on 2026-12-17: `d_logloss_addC_afterS` (pass-type/contextual terms added after the 7 spatial terms) and `d_logloss_addS_afterC` (the reverse order), each with `_lo`/`_hi`/`p_` columns, all from 500 paired match-clustered bootstrap draws on the same set of out-of-fold predictions; the two depend on entry order and are not additive. S26 only transcribes per-fold selections from `hyperparameters_frozen.json` and refits nothing.

## 6. Figures

- `06_figures.py` draws only from result tables and prediction caches; no manual edits. Outputs are 300 dpi PNG and vector PDF.
- Reliability points in Figure 4 use pooled 10 equal-width bins; the legend reports ECE per model, matching Table 2.
- Figure numbers follow first citation in the text (Figure 1 decision curve, Figure 2 gain retention, Figure 3 shift and degradation, Figure 4 reliability, Figure 5 ablation and attribution).
