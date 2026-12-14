"""Stage 5: one row per ball action, all matches -> outputs/features.parquet.

Each row describes the moment of an action and, in shot_10s, whether the acting team shoots (or
scores) within the next shot_model.label_horizon_s seconds of the same half. Everything is turned
so the acting team attacks towards +x: its goal to attack is at (+52.5, 0).

Only the label may look ahead. So the features:
- use positions_raw, not the smoothed positions: the smoothing window reaches 0.5 s into the future;
- count time since winning the ball from earlier events only;
- leave out ball status (missing in 132831 and 132877) and speeds (faulty in parts of 132831).

Left out as rows: SHOT and GOAL (the action type would give the answer away) and OUT (play has
stopped, and its team is unreliable). Shots logged in the shooter's own half are provider errors,
mostly clearances, and do not count as shots in the label.

    python -m src.features
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.shape import team_shape

KEY = ["half", "frame"]
GOAL_HALF_WIDTH_M = 3.66
RESTARTS = ["THROW IN", "FREE KICK"]
ACTIONS = ["PASS", "DRIVE", "HIGH PASS", "CROSS", "THROW IN", "FREE KICK", "HEADER",
           "PLAYER SUCCESSFUL TACKLE", "BALL PLAYER BLOCK"]
BALL_FEATURES = ["ball_x", "ball_y", "goal_distance", "goal_angle", "action", "time_since_win"]
TRACKING_FEATURES = ["defenders_in_way", "nearest_defender", "def_compactness", "def_line_height",
                     "attackers_ahead"]


def time_since_win(events: pd.DataFrame, fps: int, gap_s: float) -> pd.Series:
    """Seconds since the acting team's current spell on the ball began (0 for its first action).

    A spell begins when the other team acted last, at a new half, after OUT, at a throw-in or
    free kick, and when gap_s seconds or more pass without an action: most gaps that long are
    stoppages nobody logged (heuristic). Expects events in match order.
    """
    previous = events.groupby("half")[["team", "label", "frame"]].shift()
    begins = ((previous["team"] != events["team"]) | (previous["label"] == "OUT")
              | events["label"].isin(RESTARTS) | (events["frame"] - previous["frame"] >= gap_s * fps))
    first = events["frame"].groupby(begins.cumsum()).transform("first")
    return (events["frame"] - first) / fps


def shot_soon(events: pd.DataFrame, is_shot: pd.Series, horizon_frames: int) -> pd.Series:
    """True where a later shot by the same team, in the same half, comes within the horizon."""
    soon = pd.Series(False, index=events.index)
    for team in ("A", "B"):
        shot_frame = events["frame"].where(is_shot & (events["team"] == team))
        following = shot_frame.groupby(events["half"]).bfill()
        soon |= (events["team"] == team) & (following - events["frame"] <= horizon_frames)
    return soon


def goal_angle(x: np.ndarray, y: np.ndarray, goal_x: float) -> np.ndarray:
    """Angle (radians) between the lines from (x, y) to the two posts."""
    near, far = (np.arctan2(post - y, goal_x - x) for post in (-GOAL_HALF_WIDTH_M, GOAL_HALF_WIDTH_M))
    return np.abs(far - near)


def tracking_features(rows: pd.DataFrame, positions: pd.DataFrame, goal_x: float) -> pd.DataFrame:
    """Counts and distances from player positions (metres) at each row's frame, outfielders only.

    rows needs half, frame, team, player_id, flip, ball_x, ball_y. NaN where no player is tracked.
    """
    base = rows[[*KEY, "team", "player_id", "flip", "ball_x", "ball_y"]].rename_axis("row").reset_index()
    p = positions.loc[positions["role"] == "player", [*KEY, "team", "player_id", "x_m", "y_m"]]
    p = base.merge(p, on=KEY, suffixes=("", "_p"))
    x, y = p["x_m"] * p["flip"], p["y_m"] * p["flip"]
    defends = p["team_p"].astype(str) != p["team"]
    actor = (p["player_id_p"] == p["player_id"]).fillna(False).astype(bool)

    # Inside the triangle ball-post-post: between ball and goal line, and between the two sight lines
    t = (x - p["ball_x"]) / (goal_x - p["ball_x"]).where(p["ball_x"] < goal_x)
    low = p["ball_y"] + (-GOAL_HALF_WIDTH_M - p["ball_y"]) * t
    high = p["ball_y"] + (GOAL_HALF_WIDTH_M - p["ball_y"]) * t
    p["in_way"] = defends & t.between(0, 1) & (y >= low) & (y <= high)
    p["ahead"] = ~defends & ~actor & (x > p["ball_x"])
    p["distance"] = np.hypot(x - p["ball_x"], y - p["ball_y"]).where(defends)
    g = p.groupby("row")
    return pd.DataFrame({"defenders_in_way": g["in_way"].sum(), "nearest_defender": g["distance"].min(),
                         "attackers_ahead": g["ahead"].sum()}).reindex(rows.index)


def build(events: pd.DataFrame, ball: pd.DataFrame, positions: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Feature rows for one match. event is the action's row number in events.parquet."""
    fps, length_m, width_m = cfg["video"]["fps"], cfg["pitch"]["length_m"], cfg["pitch"]["width_m"]
    goal_x = length_m / 2
    ev = events.astype({"label": str, "team": str, "team_side": str}).rename_axis("event").reset_index()
    ev = ev.merge(ball[[*KEY, "x_m", "y_m"]], on=KEY, how="left", validate="many_to_one")
    ev["flip"] = np.where(ev["team_side"] == "left", 1, -1)   # the left side attacks +x
    # On the pitch: for a corner or throw-in the ball can be just behind the line
    ev["ball_x"] = (ev["x_m"] * ev["flip"]).clip(-goal_x, goal_x)
    ev["ball_y"] = (ev["y_m"] * ev["flip"]).clip(-width_m / 2, width_m / 2)
    ev["goal_distance"] = np.hypot(goal_x - ev["ball_x"], ev["ball_y"])
    ev["goal_angle"] = goal_angle(ev["ball_x"].to_numpy(), ev["ball_y"].to_numpy(), goal_x)
    ev["time_since_win"] = time_since_win(ev, fps, cfg["shot_model"]["possession_gap_s"])

    is_shot = ev["label"].isin(cfg["shot_model"]["shot_labels"])
    wrong_end = is_shot & (ev["ball_x"] < 0)
    ev["shot_10s"] = shot_soon(ev, is_shot & ~wrong_end, cfg["shot_model"]["label_horizon_s"] * fps)

    rows = ev[~is_shot & (ev["label"] != "OUT")].rename(columns={"label": "action"})
    at_events = positions.merge(rows[KEY].drop_duplicates(), on=KEY)
    rows = rows.join(tracking_features(rows, at_events, goal_x))
    shape = team_shape(at_events, length_m, width_m, cfg["shape"]["line_height_players"])
    rows = rows.merge(shape, on=KEY, how="left", validate="many_to_one")
    a_acts = rows["team"] == "A"
    for feature, stat in (("def_compactness", "compactness"), ("def_line_height", "line_height")):
        rows[feature] = rows[f"{stat}_b"].where(a_acts, rows[f"{stat}_a"])

    rows["action"] = pd.Categorical(rows["action"], categories=ACTIONS)
    if rows["action"].isna().any():
        raise ValueError("unknown action label")
    numeric = [f for f in BALL_FEATURES + TRACKING_FEATURES if f != "action"]
    rows[numeric] = rows[numeric].astype(np.float32)
    print(f"{int(wrong_end.sum())} wrong-end shots ignored")
    return rows[["match_id", "event", *KEY, "team", "player_id", *BALL_FEATURES, *TRACKING_FEATURES,
                 "shot_10s"]]


def load_tables(match: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """events, ball and positions_raw of one match."""
    d = ROOT / load_config()["paths"]["outputs"] / str(match)
    return tuple(pd.read_parquet(d / f"{n}.parquet") for n in ("events", "ball", "positions_raw"))


def main() -> None:
    cfg, t0, parts = load_config(), time.time(), []
    for split in ("train", "validation", "test"):
        for match in cfg["matches"][split]:
            print(match, end=": ")
            rows = build(*load_tables(match), cfg)
            rows.insert(1, "split", split)
            parts.append(rows)
    out = ROOT / cfg["paths"]["outputs"] / "features.parquet"
    table = pd.concat(parts, ignore_index=True)
    table.to_parquet(out, index=False)
    print(f"wrote {out.relative_to(ROOT)}: {len(table):,} rows, {out.stat().st_size / 1e6:.1f} MB, "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
