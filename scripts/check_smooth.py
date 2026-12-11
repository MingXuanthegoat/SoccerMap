"""Compare Savitzky-Golay windows on real data and plot the chosen one.

For each window: top speed and distance per player, and how often speed reads ~0 while
the player is actually moving (stairs surviving). Then plots raw vs smoothed for one
player and a speed histogram, using positions.parquet (the window in config).

    python -m scripts.check_smooth --match 128057 --windows 13 25 51
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.smooth import smooth_positions


def per_player(pos: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Top speed (m/s), distance (km), minutes and distance per 90 min, per player."""
    g = pos.groupby("player_id")
    out = pd.DataFrame({
        "role": g["role"].first(),
        "minutes": g.size() / fps / 60,
        "top_speed": g["speed"].max(),
        "p99_speed": g["speed"].quantile(0.99),
        "distance_km": g["speed"].sum() / fps / 1000,
    })
    out["km_per_90"] = out["distance_km"] / out["minutes"] * 90
    return out


def compare(match: int, windows: list[int]) -> None:
    cfg = load_config()
    s, fps = cfg["smoothing"], cfg["video"]["fps"]
    d = ROOT / cfg["paths"]["outputs"] / str(match)
    raw = pd.read_parquet(d / "positions_raw.parquet")

    rows = []
    for w in windows:
        pos = smooth_positions(raw, w, s["savgol_polyorder"], fps, s["max_speed_mps"])
        pp = per_player(pos, fps)
        out = pp[pp["role"] == "player"]
        full = out[out["minutes"] > 80]
        # Stairs check: fraction of frames with speed < 0.2 m/s while the 2 s average speed > 1.5 m/s
        avg2s = pos.groupby("player_id")["speed"].transform(lambda v: v.rolling(51, center=True).mean())
        stairs = ((pos["speed"] < 0.2) & (avg2s > 1.5)).mean()
        rows.append({
            "window": w, "seconds": w / fps,
            "outfield top speed (median)": out["top_speed"].median(),
            "outfield top speed (max)": out["top_speed"].max(),
            "p99 speed (median)": out["p99_speed"].median(),
            "km per 90 (median, >80 min)": full["km_per_90"].median(),
            "false stops %": 100 * stairs,
            "NaN velocity rows": int(pos["speed"].isna().sum()),
        })
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def plots(match: int) -> None:
    cfg = load_config()
    fps = cfg["video"]["fps"]
    d = ROOT / cfg["paths"]["outputs"] / str(match)
    raw = pd.read_parquet(d / "positions_raw.parquet")
    pos = pd.read_parquet(d / "positions.parquet")

    print("\n== positions.parquet ==")
    print(pos.dtypes.to_dict())
    pp = per_player(pos, fps).sort_values("top_speed", ascending=False)
    print("\nper player (top 8 by top speed):")
    print(pp.head(8).round(2).to_string())
    print("\nslowest outfield top speeds:")
    print(pp[pp["role"] == "player"].tail(4).round(2).to_string())

    # one busy outfield player, 20 s in the 1st half around their fastest moment
    pid = pp[(pp["role"] == "player") & (pp["minutes"] > 80)].index[0]
    p = pos[(pos["player_id"] == pid) & (pos["half"] == 1)]
    f0 = int(p.loc[p["speed"].idxmax(), "frame"]) - 250
    sel = lambda df: df[(df["player_id"] == pid) & (df["half"] == 1) & df["frame"].between(f0, f0 + 500)]
    r, sm = sel(raw), sel(pos)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    axes[0].step(r["t_sec"], r["x_m"], where="post", color="grey", label="raw x (grid)")
    axes[0].plot(sm["t_sec"], sm["x_m"], color="tab:red", label="smoothed x")
    axes[0].set(title=f"player {pid}: x over 20 s", xlabel="t (s)", ylabel="x (m)")
    axes[0].legend()
    naive = np.hypot(r["x_m"].diff(), r["y_m"].diff()) * fps
    axes[1].plot(r["t_sec"], naive, color="grey", lw=0.8, label="naive frame diff")
    axes[1].plot(sm["t_sec"], sm["speed"], color="tab:red", label="smoothed speed")
    axes[1].set(title="speed", xlabel="t (s)", ylabel="m/s", ylim=(0, 15))
    axes[1].legend()
    axes[2].hist(pos.loc[pos["role"] == "player", "speed"].dropna(), bins=np.arange(0, 10.25, 0.25),
                 color="tab:red")
    for t in (cfg["thresholds"]["high_speed_mps"], cfg["thresholds"]["sprint_speed_mps"]):
        axes[2].axvline(t, color="black", ls="--", lw=0.8)
    axes[2].set(title="outfield speed distribution (dashed: high speed, sprint)", xlabel="m/s", yscale="log")
    out = d / "check_smooth.png"
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    print(f"\nsaved {out.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=load_config()["matches"]["demo"])
    ap.add_argument("--windows", type=int, nargs="*", default=[13, 25, 51])
    args = ap.parse_args()
    if args.windows:
        compare(args.match, args.windows)
    if (ROOT / load_config()["paths"]["outputs"] / str(args.match) / "positions.parquet").exists():
        plots(args.match)


if __name__ == "__main__":
    main()
