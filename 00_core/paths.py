"""Project-wide paths, configuration loading and table provenance helpers.

Every script in this pipeline imports ROOT paths from here so that no stage
hard-codes a directory name.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CORE = ROOT / "00_core"
LIT = ROOT / "01_literature"
DATA = ROOT / "02_data"
RAW = DATA / "raw"
RAW_MATCHES = RAW / "matches"
RAW_EVENTS = RAW / "events"
RAW_META = RAW / "meta"
INTERIM = DATA / "interim"
FEATURES_DIR = ROOT / "03_features"
MODEL_DIR = ROOT / "04_modeling"
TRANSFER_DIR = ROOT / "05_transfer"
CALIB_DIR = ROOT / "06_calibration"
FIG_DIR = ROOT / "07_figures_tables"
FIGURES = FIG_DIR / "figures"
TABLES = FIG_DIR / "tables"
PAPER = ROOT / "08_paper"
LOGS = ROOT / "09_logs"

for _d in (INTERIM, FIGURES, TABLES, LOGS, RAW_META):
    _d.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = DATA / "config_frozen.json"


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def comp_table() -> dict[str, dict]:
    """key -> competition metadata (includes competition_id / season_id)."""
    return {c["key"]: c for c in load_config()["competitions"]}


def write_table(df, name: str, script: str, subdir: Path | None = None, index: bool = False) -> Path:
    """Write a result table plus a provenance side-car file.

    Numbers in the manuscript must be traceable to a file written here; no table
    is ever edited by hand.
    """
    out_dir = subdir or TABLES
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=index, encoding="utf-8")
    prov = {
        "table": name,
        "script": script,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rows": int(len(df)),
        "columns": list(map(str, df.columns)),
    }
    (out_dir / f"{name}.provenance.json").write_text(
        json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path


def write_json(obj, path: Path, **kwargs) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, **kwargs), encoding="utf-8")
    return path
