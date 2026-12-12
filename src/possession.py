"""Stage 4a: which team has the ball in each frame.

Events decide who: a team keeps the ball from its event until the other team's next event.
The clock stops on OUT and GOAL events, and wherever the ball track's status says the ball
is dead. Status is needed because some stoppages (often after a shot) have no OUT event.

Run through src.frame_stats.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEAD = "dead"


def nearest_team(tied: pd.DataFrame, ball: pd.DataFrame, positions: pd.DataFrame) -> pd.Series:
    """Team of the player nearest the ball (metres), indexed by (half, frame) of tied."""
    keys = tied[["half", "frame"]].drop_duplicates()
    near = positions.merge(keys, on=["half", "frame"]).merge(
        ball[["half", "frame", "x_m", "y_m"]], on=["half", "frame"], suffixes=("", "_ball"))
    near["dist"] = np.hypot(near["x_m"] - near["x_m_ball"], near["y_m"] - near["y_m_ball"])
    near = near.sort_values("dist").drop_duplicates(["half", "frame"])
    return near.set_index(["half", "frame"])["team"].astype(str)


def holder_changes(events: pd.DataFrame, ball: pd.DataFrame, positions: pd.DataFrame,
                   stop_labels: list[str]) -> pd.DataFrame:
    """One row per event frame: half, frame, holder ("A", "B" or "dead").

    If several events share a frame, a stoppage wins; if both teams act, the player
    nearest the ball decides.
    """
    ev = events[["half", "frame"]].copy()
    is_stop = events["label"].isin(stop_labels)
    ev["holder"] = events["team"].astype(str).mask(is_stop, DEAD)

    live = ev[~is_stop]
    tied = live[live.groupby(["half", "frame"])["holder"].transform("nunique") > 1]
    if len(tied):
        winner = nearest_team(tied, ball, positions)
        keys = pd.MultiIndex.from_frame(tied[["half", "frame"]])
        ev.loc[tied.index, "holder"] = winner.reindex(keys).to_numpy()

    ev["stop"] = is_stop
    ev = ev.sort_values(["half", "frame", "stop"], kind="stable")
    return ev.drop_duplicates(["half", "frame"], keep="last")[["half", "frame", "holder"]]


def possession(events: pd.DataFrame, ball: pd.DataFrame, positions: pd.DataFrame,
               stop_labels: list[str], dead_status: int) -> pd.DataFrame:
    """Return half, frame, possession ("A"/"B", missing when the ball is dead) per ball frame."""
    changes = holder_changes(events, ball, positions, stop_labels)
    frames = ball[["half", "frame", "status"]].sort_values(["frame", "half"])
    out = pd.merge_asof(frames, changes.sort_values("frame"), on="frame", by="half")
    holder = out["holder"].where(out["status"] != dead_status)
    out["possession"] = pd.Categorical(holder, categories=["A", "B"])  # "dead" becomes missing
    return out[["half", "frame", "possession"]].sort_values(["half", "frame"], ignore_index=True)
