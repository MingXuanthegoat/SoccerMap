"""Running match stats per team: goals, shots, shots on target, passes, pass accuracy.

Goals are separate events from SHOT in the dataset, so shots = SHOT + GOAL.
The dataset has no on-target label and no pass outcome; both are estimated:
- On target: a goal, or a shot whose next touch is the other team's goalkeeper, where the
  ball is either tipped out or stays in play for the next second.
- Completed pass: the next action is by the same team and is not OUT.
An estimate is only counted once the next action has happened, so the panel never knows
the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SHOTS = ["SHOT", "GOAL"]
PASSES = ["PASS", "HIGH PASS", "CROSS"]


def classify(events: pd.DataFrame, ball: pd.DataFrame, positions: pd.DataFrame,
             dead_status: int, alive_frames: int) -> pd.DataFrame:
    """Events in order, plus known (frame the outcome is clear), on_target and completed."""
    ev = events.sort_values(["half", "frame"], kind="stable").reset_index(drop=True)
    ev["team"] = ev["team"].astype(str)
    following = ev.groupby("half")[["label", "team", "player_id", "frame"]].shift(-1)

    # OUT events carry an unreliable team, so the goalkeeper's team comes from positions.
    keepers = (positions.loc[positions["role"] == "goalkeeper", ["player_id", "team"]]
               .drop_duplicates("player_id").set_index("player_id")["team"].astype(str))
    keeper_team = following["player_id"].map(keepers)
    saved = keeper_team.notna() & (keeper_team != ev["team"])

    status = {h: g.set_index("frame")["status"] for h, g in ball.groupby("half")}
    goes_dead = pd.Series([
        bool((status[h].loc[f:f + alive_frames] == dead_status).any())
        if label == "SHOT" else False
        for h, f, label in zip(ev["half"], ev["frame"], ev["label"])])

    is_goal = ev["label"] == "GOAL"
    ev["on_target"] = is_goal | ((ev["label"] == "SHOT") & saved
                                 & ((following["label"] == "OUT") | ~goes_dead))
    ev["completed"] = (ev["label"].isin(PASSES) & (following["team"] == ev["team"])
                       & (following["label"] != "OUT"))
    ev["known"] = following["frame"].where(~is_goal, ev["frame"])
    return ev


def running_totals(classified: pd.DataFrame, half: int, frames: np.ndarray) -> dict[str, dict]:
    """Totals from kickoff up to each frame of one half: {team: {stat: array}}."""
    def count(rows: pd.DataFrame, when: str) -> np.ndarray:
        before = int((rows["half"] < half).sum())
        now = np.sort(rows.loc[rows["half"] == half, when].dropna().to_numpy())
        return before + np.searchsorted(now, frames, "right")

    out = {}
    for team, e in classified.groupby("team"):
        passes = e[e["label"].isin(PASSES)]
        judged = count(passes[passes["known"].notna()], "known")
        out[team] = {
            "goals": count(e[e["label"] == "GOAL"], "frame"),
            "shots": count(e[e["label"].isin(SHOTS)], "frame"),
            "on_target": count(e[e["on_target"]], "known"),
            "passes": count(passes, "frame"),
            "pass_accuracy": 100 * count(passes[passes["completed"]], "known") / np.maximum(judged, 1),
        }
    return out
