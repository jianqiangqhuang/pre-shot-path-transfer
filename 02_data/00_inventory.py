"""Inventory of the frozen competition set (stage P1).

Reads only local raw files: match metadata plus the parsed shot table, and
reports competitions x seasons x matches x shots x goals, including the share
of open-play shots that the main analysis keeps.

Outputs
-------
02_data/interim/inventory_by_competition.csv
07_figures_tables/tables/tab0_inventory.csv
09_logs/00_inventory.log
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "00_core"))
from paths import INTERIM, LOGS, RAW_MATCHES, RAW_META, load_config, write_table  # noqa: E402

LOG = LOGS / "00_inventory.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> int:
    cfg = load_config()
    rows = []
    for comp in cfg["competitions"]:
        f = RAW_MATCHES / f"{comp['competition_id']}_{comp['season_id']}.json"
        n_matches = len(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else 0
        rows.append({
            "competition_key": comp["key"], "competition": comp["name"],
            "season": comp["season"], "gender": comp["gender"], "level": comp["level"],
            "country": comp["country"], "era": comp["era"],
            "matches_in_repo": n_matches,
        })
    inv = pd.DataFrame(rows)

    shots = pd.read_parquet(INTERIM / "shots_paths.parquet")
    agg = shots.groupby("competition_key").agg(
        matches_parsed=("match_id", "nunique"),
        shots=("is_goal", "size"),
        goals=("is_goal", "sum"),
        penalties=("is_penalty", "sum"),
        set_piece_shots=("is_set_piece", "sum"),
        open_play_shots=("is_open_play", "sum"),
        xg_coverage=("statsbomb_xg", lambda s: float(s.notna().mean())),
        mean_shots_per_match=("match_id", lambda s: len(s) / s.nunique()),
    ).reset_index()
    inv = inv.merge(agg, on="competition_key", how="left")
    inv["goal_rate"] = (inv["goals"] / inv["shots"]).round(4)
    inv["open_play_share"] = (inv["open_play_shots"] / inv["shots"]).round(4)
    for c in ("xg_coverage", "mean_shots_per_match"):
        inv[c] = inv[c].round(4)
    inv = inv.sort_values(["gender", "level", "competition_key"]).reset_index(drop=True)

    inv.to_csv(INTERIM / "inventory_by_competition.csv", index=False)
    write_table(inv, "tab0_inventory", "02_data/00_inventory.py")
    log(inv.to_string(index=False))
    log(f"total shots={int(inv.shots.sum())} open_play={int(inv.open_play_shots.sum())} "
        f"matches={int(inv.matches_parsed.sum())}")

    meta_path = RAW_META / "download_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        log(f"upstream commit={meta.get('upstream_commit')} "
            f"downloaded_at={meta.get('downloaded_at_utc')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
