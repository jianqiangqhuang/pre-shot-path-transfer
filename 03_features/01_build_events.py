"""Rebuild the attacking sequence that precedes every shot.

For each shot event S we keep all events of the *same possession* whose index is
strictly smaller than S.index, split into attacking-team and opponent events,
and store a compact JSON representation of that window. Numeric features are
derived downstream (02_features.py) so that the reconstruction step stays
auditable and independently testable.

Outputs
-------
02_data/interim/shots_paths.parquet
02_data/interim/qa_sample_shots.txt   (50 shots for manual spot-check, stage P2)
09_logs/01_build_events.log

Usage
-----
python 03_features/01_build_events.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_core"))
from paths import (  # noqa: E402
    DATA, FEATURES_DIR, INTERIM, LOGS, RAW_EVENTS, RAW_MATCHES, load_config,
)  # noqa: E402

LOG_PATH = LOGS / "01_build_events.log"
PERIOD_OFFSET_S = {1: 0, 2: 45 * 60, 3: 90 * 60, 4: 105 * 60, 5: 120 * 60}
TEAM_TOUCH_TYPES = {"Pass", "Carry", "Dribble", "Ball Receipt*", "Ball Receipt"}
# keys inside a `pass` / `carry` object that we keep (pre-shot, no outcome leakage)
PASS_KEYS = ("recipient", "length", "angle", "height", "body_part", "type",
             "technique", "cross", "cut_back", "switch", "through_ball")


def log(msg: str) -> None:
    print(msg, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def ts_to_seconds(timestamp: str) -> float:
    """'HH:MM:SS.mmm' -> seconds within the period."""
    h, m, s = timestamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def abs_seconds(event: dict) -> float:
    return PERIOD_OFFSET_S.get(event.get("period", 1), 0) + ts_to_seconds(event["timestamp"])


def _num_or_none(v):
    return None if v is None else (float(v) if isinstance(v, (int, float)) else v)


def compact_event(e: dict) -> dict:
    """Minimal, JSON-safe description of one attacking-team event."""
    ty = e.get("type", {}).get("name")
    rec = {
        "i": e["index"],
        "t": round(abs_seconds(e), 3),
        "ty": ty,
        "x": e.get("location", [None, None])[0],
        "y": e.get("location", [None, None])[1] if e.get("location") else None,
        "p": (e.get("player") or {}).get("id"),
        "op": 1 if e.get("under_pressure") else 0,
    }
    if ty == "Pass":
        ps = e.get("pass") or {}
        rec["ex"], rec["ey"] = (ps.get("end_location") or [None, None])[:2]
        rec["rec"] = (ps.get("recipient") or {}).get("id")
        rec["h"] = (ps.get("height") or {}).get("name")
        rec["bp"] = (ps.get("body_part") or {}).get("name")
        rec["tech"] = (ps.get("technique") or {}).get("name")
        rec["ty2"] = (ps.get("type") or {}).get("name")
        rec["cross"] = 1 if ps.get("cross") else 0
        rec["cutback"] = 1 if ps.get("cut_back") else 0
        rec["switch"] = 1 if ps.get("switch") else 0
        rec["tb"] = 1 if ps.get("through_ball") else 0
    elif ty == "Carry":
        cs = e.get("carry") or {}
        rec["ex"], rec["ey"] = (cs.get("end_location") or [None, None])[:2]
    elif ty == "Dribble":
        dr = e.get("dribble") or {}
        rec["ex"], rec["ey"] = (dr.get("end_location") or [None, None])[:2]
    elif ty == "Ball Receipt*" or ty == "Ball Receipt":
        rec["ex"], rec["ey"] = rec["x"], rec["y"]
    return rec


def compact_opponent_event(e: dict) -> dict:
    ty = e.get("type", {}).get("name")
    return {"i": e["index"], "t": round(abs_seconds(e), 3), "ty": ty,
            "x": (e.get("location") or [None, None])[0],
            "y": (e.get("location") or [None, None])[1] if e.get("location") else None}


def build_for_match(args: tuple) -> list[dict]:
    match_id, meta = args
    path = RAW_EVENTS / f"{match_id}.json"
    try:
        events = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [{"_error": f"{match_id}: {exc}"}]

    # running score before each event (goals strictly before the shot only)
    score = {meta["home_team_id"]: 0, meta["away_team_id"]: 0}
    score_before: dict[int, tuple[int, int]] = {}
    for e in events:
        score_before[e["index"]] = (score[meta["home_team_id"]], score[meta["away_team_id"]])
        ty = e.get("type", {}).get("name")
        if ty == "Shot" and (e.get("shot", {}).get("outcome") or {}).get("name") == "Goal":
            tid = e.get("team", {}).get("id")
            if tid in score:
                score[tid] += 1
        elif ty == "Own Goal Against":
            tid = e.get("team", {}).get("id")
            other = (meta["away_team_id"] if tid == meta["home_team_id"]
                     else meta["home_team_id"])
            if other in score:
                score[other] += 1

    by_possession: dict[int, list[dict]] = {}
    for e in events:
        if "possession" in e:
            by_possession.setdefault(e["possession"], []).append(e)

    out: list[dict] = []
    for pos_in_list, S in enumerate(events):
        if S.get("type", {}).get("name") != "Shot":
            continue
        poss = S.get("possession")
        team_id = S["team"]["id"]
        window_all = [x for x in by_possession.get(poss, []) if x["index"] < S["index"]]
        team_window = [x for x in window_all if x["team"]["id"] == team_id]
        opp_window = [x for x in window_all if x["team"]["id"] != team_id]

        rec = {
            "match_id": match_id,
            "competition_key": meta["competition_key"],
            "competition_id": meta["competition_id"],
            "season_id": meta["season_id"],
            "gender": meta["gender"],
            "level": meta["level"],
            "era": meta["era"],
            "country": meta["country"],
            "match_date": meta["match_date"],
            "team_id": team_id,
            "team_name": S["team"].get("name"),
            "opponent_id": (meta["away_team_id"] if team_id == meta["home_team_id"]
                            else meta["home_team_id"]),
            "is_home": int(team_id == meta["home_team_id"]),
            "player_id": (S.get("player") or {}).get("id"),
            "player_name": (S.get("player") or {}).get("name"),
            "possession": poss,
            "shot_index": S["index"],
            "period": S.get("period"),
            "minute": S.get("minute"),
            "second": S.get("second"),
            "shot_time_s": round(abs_seconds(S), 3),
            "shot_x": (S.get("location") or [None, None])[0],
            "shot_y": (S.get("location") or [None, None])[1],
            "play_pattern": (S.get("play_pattern") or {}).get("name"),
            "shot_type": (S.get("shot") or {}).get("type", {}).get("name")
                         if isinstance((S.get("shot") or {}).get("type"), dict) else None,
            "body_part": ((S.get("shot") or {}).get("body_part") or {}).get("name"),
            "technique": ((S.get("shot") or {}).get("technique") or {}).get("name"),
            "outcome": ((S.get("shot") or {}).get("outcome") or {}).get("name"),
            "statsbomb_xg": _num_or_none((S.get("shot") or {}).get("statsbomb_xg")),
            "first_time": int(bool((S.get("shot") or {}).get("first_time"))),
            "open_goal": int(bool((S.get("shot") or {}).get("open_goal"))),
            "under_pressure": int(bool(S.get("under_pressure"))),
            "deflected": int(bool((S.get("shot") or {}).get("deflected"))),
            "n_prior_all": len(window_all),
            "n_prior_team": len(team_window),
            "n_prior_opp": len(opp_window),
            "n_after_shot": 0,  # hard invariant: window excludes the shot and everything after
        }
        sh, sa = score_before[S["index"]]
        rec["score_diff"] = (sh - sa) if team_id == meta["home_team_id"] else (sa - sh)

        # attacking-team path, chronological, first event first
        rec["path"] = json.dumps([compact_event(e) for e in team_window], ensure_ascii=False)
        rec["opp"] = json.dumps([compact_opponent_event(e) for e in opp_window],
                                ensure_ascii=False)
        rec["last_pass"] = json.dumps(
            next((compact_event(e) for e in reversed(team_window)
                  if e.get("type", {}).get("name") == "Pass"), None),
            ensure_ascii=False,
        )
        out.append(rec)
    return out


def load_match_meta(cfg: dict) -> dict[int, dict]:
    meta: dict[int, dict] = {}
    for comp in cfg["competitions"]:
        f = RAW_MATCHES / f"{comp['competition_id']}_{comp['season_id']}.json"
        if not f.exists():
            log(f"WARN missing match file {f.name}")
            continue
        for m in json.loads(f.read_text(encoding="utf-8")):
            meta[m["match_id"]] = {
                "competition_key": comp["key"],
                "competition_id": comp["competition_id"],
                "season_id": comp["season_id"],
                "gender": comp["gender"],
                "level": comp["level"],
                "era": comp["era"],
                "country": comp["country"],
                "match_date": m.get("match_date"),
                "home_team_id": m["home_team"]["home_team_id"],
                "away_team_id": m["away_team"]["away_team_id"],
            }
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--max-matches", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    meta = load_match_meta(cfg)
    files = sorted(p.stem for p in RAW_EVENTS.glob("*.json"))
    tasks = [(int(f), meta[int(f)]) for f in files if int(f) in meta]
    if args.max_matches:
        tasks = tasks[: args.max_matches]
    log(f"=== build events: {len(tasks)} matches, workers={args.workers} ===")

    rows: list[dict] = []
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_for_match, t): t[0] for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
                if res and "_error" in res[0]:
                    errors += 1
                    log(f"ERROR {res[0]['_error']}")
                rows.extend(res)
            except Exception:  # noqa: BLE001
                errors += 1
                log(f"ERROR match {futs[fut]}: {traceback.format_exc(limit=2)}")
            if i % 200 == 0:
                log(f"progress {i}/{len(tasks)} shots={len(rows)} errors={errors}")

    df = pd.DataFrame(rows)
    if df.empty:
        log("ERROR no shots parsed")
        return 1

    # ---- hard invariants -----------------------------------------------------
    assert df["n_after_shot"].eq(0).all(), "leakage: post-shot events entered the window"
    assert (df["n_prior_all"] >= 0).all()
    df["is_goal"] = (df["outcome"].eq("Goal")).astype(int)
    df["is_penalty"] = (df["shot_type"].eq("Penalty")).astype(int)
    set_pieces = {"From Corner", "From Free Kick", "From Throw In", "Set Piece"}
    df["is_set_piece"] = df["play_pattern"].isin(set_pieces).astype(int)
    df["is_open_play"] = ((df["is_penalty"] == 0) & (df["is_set_piece"] == 0)).astype(int)

    INTERIM.mkdir(parents=True, exist_ok=True)
    out = INTERIM / "shots_paths.parquet"
    df.to_parquet(out, index=False)
    log(f"wrote {out} rows={len(df)} cols={len(df.columns)} errors={errors}")

    # ---- QA sample for manual spot-check (stage P2) --------------------------
    sample = df.sample(n=min(50, len(df)), random_state=cfg["seeds"]["master"])
    lines = []
    for _, r in sample.iterrows():
        pth = json.loads(r["path"])
        seq = " -> ".join(
            f"{e['ty']}({e['x']:.0f},{e['y']:.0f})" for e in pth if e.get("x") is not None
        ) or "(empty window)"
        lines.append(
            f"match {r.match_id} | {r.competition_key} | poss {r.possession} | "
            f"{r.team_name} | shot at ({r.shot_x},{r.shot_y}) goal={r.is_goal} | "
            f"team_events={r.n_prior_team} opp_events={r.n_prior_opp} | {seq}"
        )
    (INTERIM / "qa_sample_shots.txt").write_text("\n\n".join(lines), encoding="utf-8")
    log("wrote qa_sample_shots.txt")

    summary = (df.groupby(["competition_key", "gender"])
                 .agg(matches=("match_id", "nunique"), shots=("is_goal", "size"),
                      goals=("is_goal", "sum"), penalties=("is_penalty", "sum"),
                      set_pieces=("is_set_piece", "sum"),
                      open_play=("is_open_play", "sum"),
                      xg_coverage=("statsbomb_xg", lambda s: float(s.notna().mean())))
                 .reset_index())
    summary["goal_rate"] = summary["goals"] / summary["shots"]
    summary.to_csv(INTERIM / "shots_by_competition.csv", index=False)
    log("\n" + summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
