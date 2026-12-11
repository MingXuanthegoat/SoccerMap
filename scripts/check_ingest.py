"""Sanity checks on the ingest tables, plus a plot of team A per half.

    python -m scripts.check_ingest --match 128057
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ROOT, load_config


def check(match: int) -> None:
    d = ROOT / load_config()["paths"]["outputs"] / str(match)
    pos = pd.read_parquet(d / "positions_raw.parquet")
    ball = pd.read_parquet(d / "ball.parquet")
    ev = pd.read_parquet(d / "events.parquet")

    print("== dtypes ==")
    print(pos.dtypes.to_dict())
    print("\n== nulls ==")
    print({n: int(df.isna().sum().sum()) for n, df in (("positions", pos), ("ball", ball), ("events", ev))},
          "| events without player_id:", int(ev["player_id"].isna().sum()))

    print("\n== frames per half (positions vs ball) ==")
    print(pd.DataFrame({"pos_frames": pos.groupby("half")["frame"].nunique(),
                        "pos_max_frame": pos.groupby("half")["frame"].max(),
                        "ball_rows": ball.groupby("half").size()}))

    per_frame = pos.groupby(["half", "frame"]).size()
    print("\n== players per frame ==")
    print(per_frame.value_counts().sort_index().to_dict())
    dup = pos.duplicated(["half", "frame", "player_id"]).sum()
    print("duplicate (half, frame, player_id) rows:", int(dup))

    print("\n== players per team per half (distinct ids) ==")
    print(pos.groupby(["half", "team"], observed=True)["player_id"].nunique().unstack())

    print("\n== team A goalkeeper(s): mean x per half (should flip sign) ==")
    gk = pos[(pos["role"] == "goalkeeper")]
    print(gk.groupby(["half", "team"], observed=True)["x_m"].mean().round(1).unstack())

    print("\n== x / y range ==")
    print(pos[["x_m", "y_m"]].describe().loc[["min", "max"]].round(2))

    print("\n== events by label and team ==")
    print(pd.crosstab(ev["label"], ev["team"]))

    print("\n== sample positions ==")
    print(pos.sample(5, random_state=0).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, half in zip(axes, (1, 2)):
        h = pos[(pos["half"] == half) & (pos["frame"] % 250 == 0)]
        for team, colour in (("A", "tab:red"), ("B", "tab:blue")):
            t = h[h["team"] == team]
            ax.scatter(t["x_m"], t["y_m"], s=2, alpha=0.3, color=colour, label=f"team {team}")
        g = h[h["role"] == "goalkeeper"]
        ax.scatter(g["x_m"], g["y_m"], s=10, color="black", marker="s", label="goalkeepers")
        ax.set_xlim(-57, 57)
        ax.set_ylim(36, -36)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_aspect("equal")
        ax.set_title(f"half {half}: positions every 10 s")
    axes[0].legend(loc="lower left", markerscale=4)
    out = d / "check_ingest.png"
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    print(f"\nsaved {out.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=load_config()["matches"]["demo"])
    check(ap.parse_args().match)


if __name__ == "__main__":
    main()
