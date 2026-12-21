# Feature dictionary (v1.0)

> Block definitions correspond one-to-one to `FEATURE_SETS` in `00_core/model_zoo.py` and to `feature_blocks.json`.
> Coordinates follow StatsBomb's 120x80 pitch: x increases toward the opponent's goal, y is lateral (40 is the central axis); 1 unit is about 1 yard.
> All features are computed deterministically by `03_features/02_features.py`; there is no manual judgement anywhere in the pipeline.

## 0. Blocks and model mapping

| Block | Features | Models using it |
|---|---|---|
| `shot_geom` | 6 | B1 (distance/angle only), B2, M1, M2 |
| `path_struct` | 14 | M1, M1N, M1C, M2 |
| `last_pass` | 15 | M1, M1N, M1C, M2 |
| `rhythm` | 4 | M1, M1N, M1C, M2 |
| `context` | 6 | M1C (secondary model only) |
| `seq_ngram` | 73 | M1N (order-information test) |

Model definitions: B1 = distance_goal + angle_goal; B2 = B1 + is_header + is_other_body_part + under_pressure + first_time; M1 = B2 + path_struct + last_pass + rhythm; M1N = M1 + seq_ngram; M1C = M1 + context; M2 = M1 features + gradient boosting.

## 1. Shot geometry `shot_geom`

| Feature | Definition | Range | Source field |
|---|---|---|---|
| `distance_goal` | Euclidean distance from the shot location to (120, 40) | 0 to about 120 | `shot.location` |
| `angle_goal` | Angle subtended at the shot location by the posts (120, 36) and (120, 44), radians | 0 to pi | `shot.location` |
| `is_header` | Header | {0, 1} | `shot.body_part.name` |
| `is_other_body_part` | Neither foot nor head (for example chest or other) | {0, 1} | same |
| `under_pressure` | Provider's pressure flag on the event | {0, 1} | `under_pressure` |
| `first_time` | Shot taken directly on the first touch | {0, 1} | `shot.first_time` |

## 2. Path structure `path_struct` (attacking-team events before the shot within the same possession)

| Feature | Definition | Note |
|---|---|---|
| `n_passes` | Number of `Pass` events in the window | Build-up size |
| `n_carries` | Number of `Carry` events in the window | Ball carrying |
| `n_touches` | Number of on-ball events in the window (Pass/Carry/Dribble/Ball Receipt) | |
| `n_players` | Number of distinct `player.id` values in the window | Breadth of involvement |
| `path_duration_s` | Shot time minus time of the first event in the window (seconds) | Attack duration |
| `path_length` | Sum of Euclidean distances between successive on-ball event locations | Total path length |
| `net_forward` | `shot.location.x` minus minimum location x in the window | Net forward progress |
| `max_x` / `min_x` | Extremes of location x in the window | Depth reached / starting depth |
| `tortuosity` | `path_length / max(net_forward, 1)` | Path directness |
| `lateral_span` | Range of location y in the window | Lateral stretching |
| `n_dir_switches` | Number of sign changes in successive dy increments | Side-to-side switching |
| `n_backward` | Number of successive increments with dx < 0 | Backward passes or carries |
| `path_empty` | 1 when the window contains no on-ball event | Missingness flag, kept as a dummy |

## 3. Final pass `last_pass`

Take the last attacking-team `Pass` event L in the window (operational definition: the most recent `Pass` by the shooting team within the same possession and before the shot). L is not required to be the event immediately preceding the shot, because carries, receptions or other team events may follow it, and its recipient need not be the shooter (`lp_to_shooter` records whether the recipient is the eventual shooter). If the window contains no pass, `has_last_pass=0` and the remaining features are missing (median imputation inside the model).

| Feature | Definition |
|---|---|
| `has_last_pass` | Whether a final pass exists |
| `lp_start_x` / `lp_start_y` | Start location of L |
| `lp_end_x` / `lp_end_y` | End location of L |
| `lp_distance` | Euclidean distance from start to end |
| `lp_forward` | `lp_end_x - lp_start_x` |
| `lp_angle_goal` | Angle at the shot location between the incoming ball direction and the goal centre (radians; 0 = arriving straight toward goal, pi = from behind goal) |
| `lp_is_cross` | `pass.cross` |
| `lp_is_cutback` | `pass.cut_back` |
| `lp_is_switch` | `pass.switch` |
| `lp_is_through_ball` | `pass.technique.name == "Through Ball"` |
| `lp_height` | `pass.height.name` mapped to {Ground Pass: 0, Low Pass: 1, High Pass: 2} |
| `lp_to_shooter` | `pass.recipient.id` equals the shooter's id |
| `sec_since_last_pass` | Shot time minus time of L (seconds) |

## 4. Rhythm `rhythm`

| Feature | Definition |
|---|---|
| `forward_speed` | `net_forward / max(path_duration_s, 1)` |
| `n_events_5s` | Events in the window within 5 seconds before the shot |
| `n_passes_10s` | `Pass` events within 10 seconds before the shot |
| `pass_rate` | `n_passes / max(path_duration_s, 1)` |

## 5. Context `context` (used by M1C only)

| Feature | Definition | Leakage review |
|---|---|---|
| `is_counter` | `play_pattern == "From Counter"` | Pattern annotation, pre-shot, legitimate |
| `minute` | `minute + 45 x (period - 1)`, continuous minutes | Legitimate |
| `score_diff` | Attacking team minus opponent at the shot, counting only goals with `index < shot` | Does not include the outcome of this shot |
| `is_home` | Whether the shooting team is at home | Legitimate |
| `n_opp_events` | Opponent events in the window | Defensive pressure proxy |
| `opp_pressure` | Opponent `Pressure` events in the window | Same |

## 6. Order information `seq_ngram` (used by M1N only)

| Feature | Definition |
|---|---|
| `dir_hist_0..7` | Eight-bin histogram of successive direction vectors (binned by atan2, normalised) |
| `bigram_ab` (a, b in 0..7) | Frequency of successive direction pairs, (8 x 8) = 64 dimensions, normalised by number of steps |
| `dir_entropy` | Shannon entropy of the direction histogram |

Purpose: test whether how the ball moved (order) carries information beyond how much it moved (aggregates). This is not a sequence model and is not proposed as a substitute for one.

## 7. Fields forbidden as features

`statsbomb_xg` (used only as benchmark B3), `shot.outcome` (except the label `is_goal`), any event after the shot, goalkeeper actions, final score and result, full-match aggregate statistics. `02_features.py` enforces this with assertions that stop the run on violation.
