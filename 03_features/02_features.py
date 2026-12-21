"""Turn the reconstructed possession windows into a numeric feature table.

Feature blocks (used later for ablation; see feature_blocks.json):
    shot_geom    - shot itself: distance, angle, body part, pressure, first touch
    path_struct  - path structure: pass/carry counts, path length, forward progress, tortuosity, lateral span
    last_pass    - final pass: start/end, distance, angle, cross/cutback/switch flags, height
    rhythm       - rhythm: forward speed, event density in the 5/10 s before the shot
    context      - context: counter, minute, score difference, home/away, opponent pressure events

Leakage guards at the end of this file are hard assertions, not warnings.

Outputs
-------
02_data/interim/features.parquet
03_features/feature_blocks.json
03_features/feature_dictionary.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_core"))
from paths import FEATURES_DIR, INTERIM  # noqa: E402

GOAL = np.array([120.0, 40.0])
POST_LOW = np.array([120.0, 36.0])
POST_HIGH = np.array([120.0, 44.0])

BLOCKS = {
    "path_struct": ["n_passes", "n_carries", "n_touches", "n_players",
                    "path_duration_s", "path_length", "net_forward", "max_x", "min_x",
                    "tortuosity", "lateral_span", "n_dir_switches", "n_backward",
                    "path_empty"],
    "last_pass": ["has_last_pass", "lp_start_x", "lp_start_y", "lp_end_x", "lp_end_y",
                  "lp_distance", "lp_forward", "lp_angle_goal", "lp_is_cross",
                  "lp_is_cutback", "lp_is_switch", "lp_is_through_ball", "lp_height",
                  "lp_to_shooter", "sec_since_last_pass"],
    "rhythm": ["forward_speed", "n_events_5s", "n_passes_10s", "pass_rate"],
    "context": ["is_counter", "minute", "score_diff", "is_home", "n_opp_events",
                "opp_pressure"],
    "shot_geom": ["distance_goal", "angle_goal", "is_header", "is_other_body_part",
                  "under_pressure", "first_time"],
    "seq_ngram": ([f"dir_hist_{k}" for k in range(8)]
                  + [f"bigram_{a}{b}" for a in range(8) for b in range(8)]
                  + ["dir_entropy"]),
}
PATH_BLOCKS = ["path_struct", "last_pass", "rhythm"]


def angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at point a subtended by points b and c (radians)."""
    v1, v2 = b - a, c - a
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return float("nan")
    cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.arccos(cos))


HEIGHT_MAP = {"Ground Pass": 0.0, "Low Pass": 1.0, "High Pass": 2.0}


def parse_window(path_json: str) -> list[dict]:
    try:
        return json.loads(path_json)
    except Exception:  # noqa: BLE001
        return []


def anchors(events: list[dict]) -> list[tuple[float, float]]:
    """Polyline vertices: end point of every ball-carrying event."""
    pts = []
    for e in events:
        x, y = e.get("x"), e.get("y")
        ex, ey = e.get("ex"), e.get("ey")
        if ex is not None and ey is not None:
            pts.append((float(ex), float(ey)))
        elif x is not None and y is not None:
            pts.append((float(x), float(y)))
    return pts


def geometry(events: list[dict], shot_x: float, shot_y: float) -> dict:
    touch_types = {"Pass", "Carry", "Dribble", "Ball Receipt*", "Ball Receipt"}
    touches = [e for e in events if e.get("ty") in touch_types]
    pts = anchors(events)
    n_passes = sum(1 for e in events if e.get("ty") == "Pass")
    n_carries = sum(1 for e in events if e.get("ty") == "Carry")
    players = {e.get("p") for e in events if e.get("p") is not None}

    if len(pts) >= 2:
        arr = np.asarray(pts, dtype=float)
        seg = np.diff(arr, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        path_length = float(seg_len.sum())
        n_backward = int((seg[:, 0] < 0).sum())
        dy = seg[:-1, 1] * seg[1:, 1]
        n_switches = int((dy < 0).sum())
        max_x, min_x = float(arr[:, 0].max()), float(arr[:, 0].min())
        lateral_span = float(arr[:, 1].max() - arr[:, 1].min())
    elif len(pts) == 1:
        arr = np.asarray(pts, dtype=float)
        path_length, n_backward, n_switches = 0.0, 0, 0
        max_x, min_x = float(arr[0, 0]), float(arr[0, 0])
        lateral_span = 0.0
    else:
        path_length, n_backward, n_switches = 0.0, 0, 0
        max_x = min_x = lateral_span = np.nan

    net_forward = (shot_x - min_x) if np.isfinite(min_x) else np.nan
    tortuosity = path_length / max(net_forward, 1.0) if np.isfinite(net_forward) else np.nan

    return {
        "n_passes": n_passes,
        "n_carries": n_carries,
        "n_touches": len(touches),
        "n_players": len(players),
        "path_length": path_length,
        "net_forward": net_forward,
        "max_x": max_x,
        "min_x": min_x,
        "tortuosity": tortuosity,
        "lateral_span": lateral_span,
        "n_dir_switches": n_switches,
        "n_backward": n_backward,
        "path_empty": int(len(touches) == 0),
    }


def last_pass_features(lp: dict | None, shot_x: float, shot_y: float,
                       shooter_id, shot_t: float) -> dict:
    if not lp:
        return {"has_last_pass": 0, "lp_start_x": np.nan, "lp_start_y": np.nan,
                "lp_end_x": np.nan, "lp_end_y": np.nan, "lp_distance": np.nan,
                "lp_forward": np.nan, "lp_angle_goal": np.nan, "lp_is_cross": 0,
                "lp_is_cutback": 0, "lp_is_switch": 0, "lp_is_through_ball": 0,
                "lp_height": np.nan, "lp_to_shooter": 0, "sec_since_last_pass": np.nan}
    sx, sy = lp.get("x"), lp.get("y")
    ex, ey = lp.get("ex"), lp.get("ey")
    ok = None not in (sx, sy, ex, ey)
    dist = float(np.hypot(ex - sx, ey - sy)) if ok else np.nan
    fwd = float(ex - sx) if ok else np.nan
    # Angle at the SHOT point between the pass origin and the goal centre.
    # (The angle at the pass end point is undefined whenever the pass ends exactly
    # where the shot was taken, i.e. for one-touch shots: ~30% of the sample.)
    ang = (angle_between(np.array([shot_x, shot_y], dtype=float),
                         np.array([sx, sy], dtype=float), GOAL) if ok else np.nan)
    return {
        "has_last_pass": 1,
        "lp_start_x": float(sx) if sx is not None else np.nan,
        "lp_start_y": float(sy) if sy is not None else np.nan,
        "lp_end_x": float(ex) if ex is not None else np.nan,
        "lp_end_y": float(ey) if ey is not None else np.nan,
        "lp_distance": dist,
        "lp_forward": fwd,
        "lp_angle_goal": ang,
        "lp_is_cross": int(lp.get("cross", 0)),
        "lp_is_cutback": int(lp.get("cutback", 0)),
        "lp_is_switch": int(lp.get("switch", 0)),
        "lp_is_through_ball": int(lp.get("tb", 0)),
        "lp_height": HEIGHT_MAP.get(lp.get("h"), np.nan),
        "lp_to_shooter": int(lp.get("rec") is not None and lp.get("rec") == shooter_id),
        "sec_since_last_pass": float(shot_t - lp["t"]) if lp.get("t") is not None else np.nan,
    }


def rhythm_features(events: list[dict], shot_t: float, duration: float,
                    net_forward: float, n_passes: int) -> dict:
    n5 = sum(1 for e in events if e.get("t") is not None and e["t"] >= shot_t - 5)
    p10 = sum(1 for e in events if e.get("ty") == "Pass"
              and e.get("t") is not None and e["t"] >= shot_t - 10)
    return {
        "forward_speed": net_forward / max(duration, 1.0) if np.isfinite(net_forward) else np.nan,
        "n_events_5s": n5,
        "n_passes_10s": p10,
        "pass_rate": n_passes / max(duration, 1.0),
    }


def seq_features(events: list[dict]) -> dict:
    """Order information: 8-direction histogram and direction bigrams.

    These allow a cheap test of whether the *sequence* of movement directions
    carries information beyond the aggregate path statistics (model M1N).
    """
    empty = {f"dir_hist_{k}": 0.0 for k in range(8)}
    empty.update({f"bigram_{a}{b}": 0.0 for a in range(8) for b in range(8)})
    empty["dir_entropy"] = np.nan
    pts = anchors(events)
    if len(pts) < 2:
        return empty
    seg = np.diff(np.asarray(pts, dtype=float), axis=0)
    seg = seg[np.linalg.norm(seg, axis=1) > 0.5]
    if len(seg) == 0:
        return empty
    theta = np.arctan2(seg[:, 1], seg[:, 0])
    bins = (((theta + np.pi) / (np.pi / 4)).astype(int)) % 8
    hist = np.bincount(bins, minlength=8) / len(bins)
    out = {f"dir_hist_{k}": float(hist[k]) for k in range(8)}
    big = np.zeros((8, 8))
    if len(bins) >= 2:
        np.add.at(big, (bins[:-1], bins[1:]), 1)
        big /= (len(bins) - 1)
    out.update({f"bigram_{a}{b}": float(big[a, b]) for a in range(8) for b in range(8)})
    nz = hist[hist > 0]
    out["dir_entropy"] = float(-(nz * np.log(nz)).sum())
    return out


def main() -> int:
    src = INTERIM / "shots_paths.parquet"
    df = pd.read_parquet(src)
    rows = []
    for r in df.itertuples(index=False):
        ev = parse_window(r.path)
        opp_ev = parse_window(r.opp)
        lp = json.loads(r.last_pass) if isinstance(r.last_pass, str) else None
        sx, sy = float(r.shot_x), float(r.shot_y)
        t0 = min((e["t"] for e in ev if e.get("t") is not None), default=r.shot_time_s)
        duration = max(r.shot_time_s - t0, 0.0)

        f = {"match_id": r.match_id, "competition_key": r.competition_key,
             "gender": r.gender, "level": r.level, "era": r.era,
             "team_id": r.team_id, "player_id": r.player_id,
             "is_goal": r.is_goal, "is_penalty": r.is_penalty,
             "is_set_piece": r.is_set_piece, "is_open_play": r.is_open_play,
             "play_pattern": r.play_pattern, "shot_type": r.shot_type,
             "statsbomb_xg": r.statsbomb_xg, "match_date": r.match_date,
             "possession": r.possession, "shot_index": r.shot_index,
             "n_after_shot": r.n_after_shot}

        f.update(geometry(ev, sx, sy))
        f["path_duration_s"] = duration
        f.update(last_pass_features(lp, sx, sy, r.player_id, r.shot_time_s))
        f.update(rhythm_features(ev, r.shot_time_s, duration, f["net_forward"], f["n_passes"]))
        f.update(seq_features(ev))

        f.update({
            "is_counter": int(r.play_pattern == "From Counter"),
            "minute": float(r.minute) + 45.0 * (float(r.period) - 1),
            "score_diff": float(r.score_diff),
            "is_home": int(r.is_home),
            "n_opp_events": len(opp_ev),
            "opp_pressure": sum(1 for e in opp_ev if e.get("ty") == "Pressure"),
            "distance_goal": float(np.hypot(sx - GOAL[0], sy - GOAL[1])),
            "angle_goal": angle_between(np.array([sx, sy]), POST_LOW, POST_HIGH),
            "is_header": int(r.body_part == "Head"),
            "is_other_body_part": int(r.body_part not in ("Right Foot", "Left Foot", "Head")),
            "under_pressure": int(r.under_pressure),
            "first_time": int(r.first_time),
        })
        rows.append(f)

    feat = pd.DataFrame(rows)

    # ---------------- leakage guards (hard assertions) ------------------------
    forbidden_substrings = ("statsbomb_xg", "shot_end_location", "goalkeeper",
                            "post_shot", "final_score", "match_result")
    bad_cols = [c for c in feat.columns
                if c.endswith("_outcome") and c != "is_goal"]
    assert not bad_cols, f"outcome-like columns present: {bad_cols}"
    used = [c for blk in BLOCKS.values() for c in blk]
    for c in used:
        assert not any(s in c for s in forbidden_substrings), f"forbidden feature {c}"
    assert "statsbomb_xg" not in used
    assert feat["n_after_shot"].eq(0).all(), "post-shot event leaked"
    assert feat["is_goal"].isin([0, 1]).all()

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out = INTERIM / "features.parquet"
    feat.to_parquet(out, index=False)
    (FEATURES_DIR / "feature_blocks.json").write_text(
        json.dumps({"blocks": BLOCKS, "path_blocks": PATH_BLOCKS}, indent=2), encoding="utf-8"
    )

    miss = feat[used].isna().mean().sort_values(ascending=False)
    print(f"wrote {out} rows={len(feat)} cols={len(feat.columns)}")
    print(f"open-play shots={int(feat.is_open_play.sum())} goal_rate="
          f"{feat.loc[feat.is_open_play == 1, 'is_goal'].mean():.4f}")
    print("top missing rates:\n" + miss.head(8).round(4).to_string())
    assert miss.max() < 0.30, f"unexpected missingness: {miss.head(3).to_dict()}"
    return 0


if __name__ == "__main__":
    sys.exit(main())
