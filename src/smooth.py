"""Stage 3: positions_raw.parquet -> positions.parquet with smoothed x/y and vx, vy, speed.

Positions are rounded to a 1.05 m x 0.68 m grid, so frame-to-frame differences are
0 m/s most of the time and ~26 m/s at each grid step. A Savitzky-Golay filter fits a
quadratic over a sliding window of frames; its value at the centre frame is the smoothed
position and its slope is the velocity, so speed never comes from differencing the grid.

Each player's track is smoothed per continuous run of frames: never across half-time
or a gap (e.g. a substitute who comes on mid-half starts a new run).

Speeds above smoothing.max_speed_mps are treated as glitches: the row is kept (its
position is still usable) but vx, vy and speed are set to NaN.

    python -m src.smooth --match 128057
    python -m src.smooth --match 128057 --window 25   # override config window
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.config import ROOT, load_config


def run_ids(pos: pd.DataFrame) -> np.ndarray:
    """Label each row with a run id: a new run starts at a new half, player or a frame gap.

    Expects pos sorted by player_id, half, frame.
    """
    new_run = (
        (pos["player_id"].diff() != 0)
        | (pos["half"].diff() != 0)
        | (pos["frame"].diff() != 1)
    )
    return new_run.cumsum().to_numpy()


def smooth_run(x: np.ndarray, y: np.ndarray, window: int, polyorder: int,
               fps: float) -> tuple[np.ndarray, ...]:
    """Smooth one continuous run of positions (metres) sampled at fps.

    Returns smoothed x, y (metres) and vx, vy (m/s). The window shrinks to the longest
    odd length that fits a short run; runs too short to fit the polynomial keep their
    raw positions and get NaN velocity.
    """
    n = len(x)
    w = min(window, n if n % 2 == 1 else n - 1)
    if w <= polyorder:
        nan = np.full(n, np.nan)
        return x, y, nan, nan
    dt = 1.0 / fps
    xs = savgol_filter(x, w, polyorder)
    ys = savgol_filter(y, w, polyorder)
    vx = savgol_filter(x, w, polyorder, deriv=1, delta=dt)
    vy = savgol_filter(y, w, polyorder, deriv=1, delta=dt)
    return xs, ys, vx, vy


def smooth_positions(raw: pd.DataFrame, window: int, polyorder: int, fps: float,
                     max_speed: float) -> pd.DataFrame:
    """Return positions with smoothed x_m, y_m (metres) and vx, vy, speed (m/s)."""
    pos = raw.sort_values(["player_id", "half", "frame"], ignore_index=True)
    runs = run_ids(pos)
    x = pos["x_m"].to_numpy(np.float64)
    y = pos["y_m"].to_numpy(np.float64)
    xs, ys, vx, vy = (np.empty_like(x) for _ in range(4))

    bounds = np.flatnonzero(np.diff(runs)) + 1
    starts = np.r_[0, bounds]
    ends = np.r_[bounds, len(pos)]
    short = 0
    for s, e in zip(starts, ends):
        xs[s:e], ys[s:e], vx[s:e], vy[s:e] = smooth_run(x[s:e], y[s:e], window, polyorder, fps)
        short += (e - s) < window
    speed = np.hypot(vx, vy)

    too_fast = speed > max_speed
    vx[too_fast] = vy[too_fast] = speed[too_fast] = np.nan

    print(f"{len(starts)} runs ({short} shorter than the {window}-frame window); "
          f"{int(too_fast.sum())} rows above {max_speed} m/s set to NaN velocity")

    pos["x_m"], pos["y_m"] = xs.astype(np.float32), ys.astype(np.float32)
    pos["vx"], pos["vy"], pos["speed"] = (a.astype(np.float32) for a in (vx, vy, speed))
    return pos.sort_values(["half", "frame", "player_id"], ignore_index=True)


def smooth(match: int, window: int | None = None) -> pd.DataFrame:
    """Read positions_raw.parquet, smooth, and write positions.parquet for one match."""
    cfg = load_config()
    s = cfg["smoothing"]
    window = window or s["savgol_window_frames"]
    if window % 2 == 0:
        raise ValueError(f"window must be odd, got {window}")
    d = ROOT / cfg["paths"]["outputs"] / str(match)
    raw = pd.read_parquet(d / "positions_raw.parquet")
    pos = smooth_positions(raw, window, s["savgol_polyorder"], cfg["video"]["fps"], s["max_speed_mps"])
    out = d / "positions.parquet"
    pos.to_parquet(out, index=False)
    print(f"window {window} frames ({window / cfg['video']['fps']:.2f} s): wrote "
          f"{out.relative_to(ROOT)}: {len(pos):,} rows, {out.stat().st_size / 1e6:.1f} MB")
    return pos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=load_config()["matches"]["demo"])
    ap.add_argument("--window", type=int, help="odd window length in frames (default: config)")
    args = ap.parse_args()
    smooth(args.match, args.window)


if __name__ == "__main__":
    main()
