"""Stage 4c: share of the pitch each team controls, per frame.

Every cell of a grid belongs to the team of the nearest player (Voronoi areas measured on
a grid). All players count, goalkeepers included, clipped to the pitch. Player speed and
direction are ignored, so a sprinting player controls no more than a standing one.

Run through src.frame_stats.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CHUNK_FRAMES = 200
FAR_M = 1e4  # where missing players are put, so they are never the nearest


def grid_centres(size_m: float, cell_m: float) -> np.ndarray:
    """Cell centres in metres along one pitch side, centred on 0."""
    n = round(size_m / cell_m)
    return ((np.arange(n) + 0.5) * size_m / n - size_m / 2).astype(np.float32)


def nearest_sq_dist(x: np.ndarray, y: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Squared distance (m²) to the nearest player. x, y: (frames, players) -> (frames, gy, gx)."""
    dx2 = (x[:, :, None] - gx) ** 2
    dy2 = (y[:, :, None] - gy) ** 2
    best = np.full((len(x), len(gy), len(gx)), np.inf, dtype=np.float32)
    for k in range(x.shape[1]):
        np.minimum(best, dy2[:, k, :, None] + dx2[:, k, None, :], out=best)
    return best


def control_map(xa: np.ndarray, ya: np.ndarray, xb: np.ndarray, yb: np.ndarray,
                gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Cell owner per frame: 1 = team A, 0 = team B, 0.5 = exact tie. Shape (frames, gy, gx)."""
    da, db = nearest_sq_dist(xa, ya, gx, gy), nearest_sq_dist(xb, yb, gx, gy)
    return np.where(da < db, 1.0, np.where(da > db, 0.0, 0.5)).astype(np.float32)


def team_arrays(positions: pd.DataFrame, team: str, frames: pd.MultiIndex, length_m: float,
                width_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Clipped x, y (metres) of one team as (frames, players) arrays; gaps filled with FAR_M."""
    p = positions.loc[positions["team"] == team, ["half", "frame", "x_m", "y_m"]]
    slot = p.groupby(["half", "frame"]).cumcount()
    p = p.assign(slot=slot, x_m=p["x_m"].clip(-length_m / 2, length_m / 2),
                 y_m=p["y_m"].clip(-width_m / 2, width_m / 2))
    wide = p.set_index(["half", "frame", "slot"]).unstack("slot").reindex(frames)
    return tuple(wide[c].fillna(FAR_M).to_numpy(np.float32) for c in ("x_m", "y_m"))


def pitch_control(positions: pd.DataFrame, length_m: float, width_m: float,
                  cell_m: float) -> pd.DataFrame:
    """Return half, frame, control_a, control_b: fractions of the pitch that sum to 1."""
    frames = pd.MultiIndex.from_frame(
        positions[["half", "frame"]].drop_duplicates().sort_values(["half", "frame"]))
    xa, ya = team_arrays(positions, "A", frames, length_m, width_m)
    xb, yb = team_arrays(positions, "B", frames, length_m, width_m)
    gx, gy = grid_centres(length_m, cell_m), grid_centres(width_m, cell_m)

    share = np.empty(len(frames), dtype=np.float32)
    for s in range(0, len(frames), CHUNK_FRAMES):
        c = slice(s, s + CHUNK_FRAMES)
        share[c] = control_map(xa[c], ya[c], xb[c], yb[c], gx, gy).mean(axis=(1, 2))
    # no control value if a team has no players in the frame
    share[(xa == FAR_M).all(axis=1) | (xb == FAR_M).all(axis=1)] = np.nan

    out = frames.to_frame(index=False)
    out["control_a"], out["control_b"] = share, 1 - share
    return out
