"""Stage 4b: width, length, compactness and line height of each team, per frame.

Uses outfield players only, clipped to the pitch (a throw-in taker stands outside it).
Line height is a heuristic: the mean distance of the deepest few outfielders from their
own goal line. It assumes a back four; a back three would pull in a midfielder.

Run through src.frame_stats.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError


def hull_area(points: np.ndarray) -> float:
    """Convex hull area in m² of an (n, 2) array in metres; NaN if it has no area."""
    if len(points) < 3:
        return np.nan
    try:
        return ConvexHull(points).volume  # in 2D, Qhull's volume is the area
    except QhullError:  # all points on one line
        return np.nan


def team_shape(positions: pd.DataFrame, length_m: float, width_m: float,
               line_players: int) -> pd.DataFrame:
    """Return half, frame and width_*, length_*, compactness_*, line_height_* for teams a and b.

    width, length and line_height are in metres, compactness (hull area) in m².
    """
    p = positions.loc[positions["role"] == "player",
                      ["half", "frame", "team", "team_side", "x_m", "y_m"]].copy()
    p["x_m"] = p["x_m"].clip(-length_m / 2, length_m / 2)
    p["y_m"] = p["y_m"].clip(-width_m / 2, width_m / 2)
    # distance from own goal line: the left side defends x = -length/2
    p["depth"] = length_m / 2 + p["x_m"].where(p["team_side"] == "left", -p["x_m"])
    p = p.sort_values(["half", "frame", "team", "depth"], ignore_index=True)

    key = ["half", "frame", "team"]
    g = p.groupby(key, observed=True)
    out = pd.DataFrame({
        "width": g["y_m"].max() - g["y_m"].min(),
        "length": g["x_m"].max() - g["x_m"].min(),
    })
    sizes = g.size().to_numpy()
    xy = p[["x_m", "y_m"]].to_numpy(np.float64)
    out["compactness"] = [hull_area(pts) for pts in np.split(xy, np.cumsum(sizes)[:-1])]
    deepest = p[g.cumcount() < line_players]
    out["line_height"] = deepest.groupby(key, observed=True)["depth"].mean()

    wide = out.astype(np.float32).unstack("team")
    wide.columns = [f"{stat}_{team.lower()}" for stat, team in wide.columns]
    return wide.reset_index()
