# Pre-shot passing-path features and cross-competition transfer

Code, result tables and figures for the study *"Pre-shot passing-path features add scoring information beyond shot location and generally transfer across football competitions"*.

The study asks whether the ordered passing sequence before a shot carries scoring information beyond shot location, and whether that information survives a change of competition. Event data come from the public StatsBomb open-data repository (19 competitions and seasons, 2,864 matches, 72,978 shots; 32,464 open-play, non-penalty shots and 3,471 goals in the main analysis). Ordered same-possession events are reconstructed and summarised in 39 features (shot geometry, path structure, final pass, rhythm, context, directional n-grams). Evaluation covers internal nested match-grouped cross-validation, leave-one-competition-out validation, four directional transfer blocks, probability calibration and recalibration, and comparisons against the provider's expected-goals (xG) estimates.

## Main results (reproducible from this repository)

| Result | Value |
|---|---|
| Internal nested match-grouped CV, log loss | 0.2885 (location baseline) to 0.2795 (location + path); Δ = 0.0090, 95% CI 0.0072–0.0105 |
| Leave-one-competition-out degradation (median) | 0.0003 log loss |
| Path-gain retention vs positional-gain retention | 1.01 vs 1.00, no systematic asymmetry detected |
| Final-pass gain decomposed (conditional increments, not additive) | pass-type/contextual 0.0052 vs near-shot spatial 0.0007 |
| Recalibration on target folds | per-target calibration error 0.020 to 0.015, log loss rises |
| Provider xG vs self-built models | provider xG beats every self-built model in every setting and target |
| Sole catastrophic negative transfer | a 559-shot women's cross-tournament task; attenuates as source size grows or regularisation increases |

These numbers are written by the pipeline into `07_figures_tables/tables/`; the manuscript quotes them from there.

## Repository layout

```
00_core/                 shared modules: model zoo, metrics, statistics, paths, plotting
02_data/
  config_frozen.json     frozen configuration: competitions, sample rules, seeds, folds, grids
  download_data.py       P0  download the frozen subset (resumable, three mirrors, JSON check)
  00_inventory.py        P1  inventory of competitions and shots
  data_source_log.md     provenance, licence and coverage record
03_features/
  01_build_events.py     P2  possession-window reconstruction
  02_features.py         P3  feature table plus hard leakage assertions
  feature_blocks.json    block definitions
  feature_dictionary.md  feature definitions (block, definition, source field)
04_modeling/03_train_cv.py           P4  internal nested match-grouped cross-validation
05_transfer/04_transfer.py           P5  leave-one-competition-out and T1-T4 transfer blocks
05_transfer/04b_within_competition.py  P5b within-competition baselines
06_calibration/05_calibration.py     P6  recalibration, Murphy decomposition, ablation, decision curves
07_figures_tables/07_robustness.py ... 07f_*.py   P7  robustness checks, revision and diagnostic tables
07_figures_tables/06_figures.py      P8  Figures 1-5
07_figures_tables/tables/            result tables (CSV) with .provenance.json side-cars
07_figures_tables/figures/           figure files (300 dpi PNG and vector PDF)
run_all.sh               one-command pipeline
requirements.txt         pinned dependency versions
REPRODUCE.md             step-by-step inputs, outputs and frozen seeds
```

## Running the pipeline

Requirements: Python 3.13.14 (see `requirements.txt`), a CPU is sufficient, and about 8 GB of free disk space for the raw event files. Run from the repository root:

```bash
python -m pip install -r requirements.txt
bash run_all.sh            # or: PY=/path/to/python bash run_all.sh
```

`run_all.sh` runs stages P0 to P8 in order. P0 downloads the frozen data subset into `02_data/raw/` (not stored in this repository); every later stage reads only from this repository and that folder. P2 to P5 are the most expensive steps because they fit and refit models across nested folds and transfer tasks. Each stage writes its tables to `07_figures_tables/tables/`; logs go to `09_logs/`. Outputs of the pipeline are deterministic for a given Python and library version (random seeds are fixed in `02_data/config_frozen.json`).

Step-by-step inputs, outputs, table-to-file mapping, seed details and design notes for the supplementary tables are in `REPRODUCE.md`.

## Data availability and licence

- **Event data.** Raw event JSON files are not redistributed here. They are available from the `hudl/open-data` repository (formerly `statsbomb/open-data`) under the StatsBomb Public Data User Agreement; `02_data/download_data.py` downloads the pinned subset (19 competitions and seasons; upstream commit `4b73468`, retrieved 2026-12-12). Please obtain the data from the provider and observe its terms; do not redistribute the raw files. Intermediate per-shot tables under `02_data/interim/` are also excluded because they can be used to reconstruct raw events.
- **Code.** Released under the MIT License (see `LICENSE`).
- **Tables and figures.** Produced by this pipeline from the open data; reuse is subject to the data provider's terms and to attribution of the source data to StatsBomb and the accompanying article.

## Provenance conventions

- Random seeds, fold definitions, hyperparameter grids and the competition list are fixed in `02_data/config_frozen.json`.
- Every result table is written by `00_core/paths.py::write_table` together with a `.provenance.json` side-car (table name, generating script, timestamp, row count, columns). No number in the tables is edited by hand.
- Table numbers in the manuscript do not always match file-name prefixes: supplementary table S14 is `tabS8_*`, S15 is `tabS9_*` and S16 is `tabS10_*`, because file names keep their original analysis codes. All other files match their table numbers; details are in `REPRODUCE.md`.
- Prediction caches and intermediate results (`*/results/`) are not stored here; stages regenerate them when the pipeline is run.

## Not included in this repository

The manuscript and submission materials (main text, supplementary information, cover letter, response documents) are not part of this code release. Raw and intermediate per-shot data are excluded as described above.

## Citation

If you use this code or these result tables, please cite the article. Full citation details (authors, journal, DOI, volume and pages) will be added here once available. When using the data, cite the StatsBomb open-data source as required by the provider.

## License

MIT for the code; see `LICENSE`. The data and any tables or figures derived from them remain subject to the StatsBomb Public Data User Agreement.
