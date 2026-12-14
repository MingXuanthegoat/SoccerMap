"""Check frame_stats.parquet: ranges, possession vs provider status, sample frame, timelines.

    python -m scripts.check_frame_stats --match 128057
    python -m scripts.check_frame_stats --match 128057 --half 2 --frame 37400
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import ConvexHull

from src.config import ROOT, load_config
from src.pitch_control import control_map, grid_centres

COLOURS = {"A": "#2a78d6", "B": "#d9622b"}


def check_ranges(fs: pd.DataFrame, ball: pd.DataFrame, pos: pd.DataFrame, length_m: float,
                 width_m: float) -> None:
    """Print a summary and fail on anything that cannot be right."""
    print(fs.drop(columns=["match_id", "half", "frame", "possession"])
          .describe().T[["count", "min", "mean", "max"]].round(3).to_string())
    print("\nmissing values:", fs.isna().sum()[lambda s: s > 0].to_dict())
    assert len(fs) == len(ball) and not fs.duplicated(["half", "frame"]).any()
    tracked = fs.merge(pos[["half", "frame"]].drop_duplicates())   # a few frames hold no players: no stats
    print(f"{len(fs) - len(tracked)} frames without players skipped")
    fs = tracked
    assert np.allclose(fs["control_a"] + fs["control_b"], 1, atol=1e-5)
    for t in "ab":
        assert fs[f"width_{t}"].between(0, width_m).all()
        assert fs[f"length_{t}"].between(0, length_m).all()
        assert fs[f"line_height_{t}"].between(0, length_m).all()
        assert (fs[f"compactness_{t}"] <= fs[f"width_{t}"] * fs[f"length_{t}"] + 0.01).all()
    print("range checks passed")


def check_possession(fs: pd.DataFrame, ball: pd.DataFrame, status: dict[str, int]) -> None:
    """Compare possession with the provider's status 1/2, per half and overall."""
    m = fs.merge(ball[["half", "frame", "status"]], on=["half", "frame"])
    m["provider"] = m["status"].map({status["team_a"]: "A", status["team_b"]: "B"})
    for name, g in [("1st", m[m["half"] == 1]), ("2nd", m[m["half"] == 2]), ("match", m)]:
        ours, prov = g["possession"].astype(object), g["provider"]
        both = prov.notna()
        print(f"{name:>5}: agreement {100 * (ours[both] == prov[both]).mean():.1f}%, "
              f"A share ours {100 * (ours.dropna() == 'A').mean():.1f}% "
              f"provider {100 * (prov.dropna() == 'A').mean():.1f}%, "
              f"ball dead {100 * ours.isna().mean():.1f}% of frames")


def plot_frame(ax: plt.Axes, pos: pd.DataFrame, ball: pd.DataFrame, row: pd.Series,
               cfg: dict) -> None:
    """One frame: control map, players, hulls, defensive lines and ball."""
    length_m, width_m = cfg["pitch"]["length_m"], cfg["pitch"]["width_m"]
    at = lambda df: df[(df["half"] == row["half"]) & (df["frame"] == row["frame"])]
    p, b = at(pos).copy(), at(ball).iloc[0]
    p["x_m"] = p["x_m"].clip(-length_m / 2, length_m / 2)
    p["y_m"] = p["y_m"].clip(-width_m / 2, width_m / 2)
    cell = cfg["pitch_control"]["cell_m"]
    xy = [p.loc[p["team"] == t, c].to_numpy(np.float32)[None] for t in "AB" for c in ("x_m", "y_m")]
    owner = control_map(*xy, grid_centres(length_m, cell), grid_centres(width_m, cell))[0]
    ax.imshow(owner, extent=(-length_m / 2, length_m / 2, width_m / 2, -width_m / 2),
              cmap=LinearSegmentedColormap.from_list("ab", [COLOURS["B"], COLOURS["A"]]),
              alpha=0.3, vmin=0, vmax=1)
    for t in "AB":
        team = p[p["team"] == t]
        out = team[team["role"] == "player"]
        pts = out[["x_m", "y_m"]].to_numpy()
        ax.fill(*pts[ConvexHull(pts).vertices].T, fill=False, edgecolor=COLOURS[t], lw=1.5)
        ax.scatter(team["x_m"], team["y_m"], color=COLOURS[t], edgecolor="white", s=70, zorder=3)
        own_goal = -length_m / 2 if team["team_side"].iloc[0] == "left" else length_m / 2
        line = own_goal - np.sign(own_goal) * row[f"line_height_{t.lower()}"]
        ax.axvline(line, color=COLOURS[t], ls="--", lw=1.5)
    ax.scatter(b["x_m"], b["y_m"], color="black", s=25, zorder=4)
    ax.axvline(0, color="grey", lw=0.5)
    ax.set(xlim=(-54, 54), ylim=(36, -36), aspect="equal", xlabel="x (m)", ylabel="y (m)")
    ax.set_title(
        f"half {row['half']} frame {row['frame']}, ball: {row['possession']}   "
        f"control A {row['control_a']:.0%} / B {row['control_b']:.0%}\n"
        f"A (blue): {row['width_a']:.0f} x {row['length_a']:.0f} m, {row['compactness_a']:.0f} m², "
        f"line {row['line_height_a']:.0f} m    B (orange): {row['width_b']:.0f} x "
        f"{row['length_b']:.0f} m, {row['compactness_b']:.0f} m², line {row['line_height_b']:.0f} m",
        fontsize=10)


def plots(fs: pd.DataFrame, pos: pd.DataFrame, ball: pd.DataFrame, half: int, frame: int,
          cfg: dict, path) -> None:
    """Sample frame on top; possession, control and line height over the match below."""
    fps = cfg["video"]["fps"]
    fig = plt.figure(figsize=(15, 14))
    grid = fig.add_gridspec(4, 2, height_ratios=[3.2, 1, 1, 1])
    row = fs[(fs["half"] == half) & (fs["frame"] == frame)].iloc[0]
    plot_frame(fig.add_subplot(grid[0, :]), pos, ball, row, cfg)
    for h in (1, 2):
        g = fs[fs["half"] == h]
        t = g["frame"] / fps / 60
        live = g["possession"].notna()
        cum_a = (g["possession"] == "A").cumsum() / live.cumsum() * 100
        ax = fig.add_subplot(grid[1, h - 1])
        ax.plot(t, cum_a, color=COLOURS["A"])
        ax.axhline(50, color="grey", lw=0.5)
        ax.set(ylim=(0, 100), title=f"half {h}: A possession since the half began (%)")
        smooth = lambda c: g[c].rolling(60 * fps, center=True, min_periods=1).mean()
        ax = fig.add_subplot(grid[2, h - 1])
        ax.plot(t, smooth("control_a") * 100, color=COLOURS["A"])
        ax.axhline(50, color="grey", lw=0.5)
        ax.set(ylim=(0, 100), title="A pitch control (%, 1 min average)")
        ax = fig.add_subplot(grid[3, h - 1])
        for team in "AB":
            ax.plot(t, smooth(f"line_height_{team.lower()}"), color=COLOURS[team], label=team)
        ax.set(ylim=(0, 90), xlabel="minutes", title="line height (m, 1 min average)")
        ax.legend(loc="upper right", ncols=2)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    print(f"\nsaved {path.relative_to(ROOT)}")


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=cfg["matches"]["demo"])
    ap.add_argument("--half", type=int, default=1)
    ap.add_argument("--frame", type=int, default=20000)
    args = ap.parse_args()
    d = ROOT / cfg["paths"]["outputs"] / str(args.match)
    fs, pos, ball = (pd.read_parquet(d / f"{n}.parquet") for n in ("frame_stats", "positions", "ball"))
    check_ranges(fs, ball, pos, cfg["pitch"]["length_m"], cfg["pitch"]["width_m"])
    print("\npossession vs provider status 1/2:")
    check_possession(fs, ball, cfg["ball"]["status"])
    plots(fs, pos, ball, args.half, args.frame, cfg, d / "check_frame_stats.png")


if __name__ == "__main__":
    main()
