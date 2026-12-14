"""Stage 9: average formation and pass network, per team and half -> pass_network.png.

A dot is a player's average position while their own team has the ball; its size is the passes
they made and received. A line joins two players who completed at least charts.min_pair_passes
passes between them. Completed is the estimate of src.match_stats: the next event is by a
teammate, who counts as the receiver. Both teams are turned to attack to the right.

    python -m src.charts --match 128057
"""
from __future__ import annotations

import argparse

import matplotlib
import matplotlib.patheffects

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from src.config import ROOT, load_config
from src.match_stats import classify

SURFACE, PITCH, MARKING, INK, MUTED = "#070c16", "#0e1726", "#2c3a50", "#ffffff", "#9aa7ba"
TEAM = {"A": "#f4f6f8", "B": "#3f86ff"}   # as in the web player
WHOLE_HALF = .98   # share of the half's frames; less = came on or went off


def links(classified: pd.DataFrame) -> pd.DataFrame:
    """Completed passes between each pair of teammates: half, team, p, q (p < q), passes."""
    receiver = classified.groupby("half")["player_id"].shift(-1)
    c = classified.assign(receiver=receiver)[classified["completed"]].dropna(subset=["player_id", "receiver"])
    c = c[c["player_id"] != c["receiver"]]
    c = c.assign(p=c[["player_id", "receiver"]].min(axis=1), q=c[["player_id", "receiver"]].max(axis=1))
    return c.groupby(["half", "team", "p", "q"]).size().rename("passes").reset_index()


def dots(positions: pd.DataFrame, possession: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Per half, team and player: x, y (metres, attacking +x), passes made or received, whole_half."""
    key = ["half", "team", "player_id"]
    p = positions[["half", "frame", "player_id", "team", "team_side", "x_m", "y_m"]].astype({"team": str})
    share = p.groupby(key).size() / p.groupby("half")["frame"].max()
    p = p.merge(possession, on=["half", "frame"])
    p = p[p["possession"].astype(object) == p["team"]]
    flip = np.where(p["team_side"] == "left", 1, -1)   # the left side attacks +x
    out = p.assign(x=p["x_m"] * flip, y=p["y_m"] * flip).groupby(key)[["x", "y"]].mean()
    ends = pd.concat([pairs.rename(columns={end: "player_id"}) for end in "pq"])
    out["passes"] = ends.groupby(key)["passes"].sum().reindex(out.index, fill_value=0)
    out["whole_half"] = share.reindex(out.index) > WHOLE_HALF
    return out.reset_index()


def draw(ax: plt.Axes, team: str, players: pd.DataFrame, pairs: pd.DataFrame) -> None:
    """One team in one half."""
    style = dict(fill=False, edgecolor=MARKING, lw=1.2)
    ax.add_patch(Rectangle((-52.5, -34), 105, 68, facecolor=PITCH, edgecolor=MARKING, lw=1.2))
    for x in (-52.5, 36):
        ax.add_patch(Rectangle((x, -20.16), 16.5, 40.32, **style))
    ax.add_patch(Circle((0, 0), 9.15, **style))
    ax.plot([0, 0], [-34, 34], color=MARKING, lw=1.2)
    at = players.set_index("player_id")[["x", "y"]]
    for r in pairs.itertuples():
        ax.plot(*at.loc[[r.p, r.q]].to_numpy().T, color=TEAM[team], lw=width(r.passes), alpha=.5,
                solid_capstyle="round", zorder=2)
    for r in players.itertuples():
        ax.scatter(r.x, r.y, s=size(r.passes), zorder=3, linewidths=2,
                   facecolor=TEAM[team] if r.whole_half else PITCH, edgecolor=SURFACE if r.whole_half else TEAM[team])
        # The label goes on the side (below, above, right, left) with the most room from other dots
        others = at.drop(r.player_id)
        dx, dy = max(((0, 1), (0, -1), (1, 0), (-1, 0)), key=lambda to: np.hypot(
            others["x"] - r.x - 4 * to[0], others["y"] - r.y - 4 * to[1]).min())
        gap = np.sqrt(size(r.passes)) / 2 + 3
        ax.annotate(str(r.player_id)[-3:], (r.x, r.y), (dx * gap, -dy * gap), textcoords="offset points",
                    ha={0: "center", 1: "left", -1: "right"}[dx], va={0: "center", 1: "top", -1: "bottom"}[dy],
                    color=INK, fontsize=13, zorder=4,
                    path_effects=[matplotlib.patheffects.withStroke(linewidth=3, foreground=PITCH)])
    ax.set(xlim=(-53.5, 53.5), ylim=(35, -35), aspect="equal")   # y grows towards the camera
    ax.axis("off")


def width(passes: float) -> float:
    """Line width in points."""
    return .32 * passes


def size(passes: float) -> float:
    """Dot area in square points."""
    return 60 + 4.5 * passes


def run(match: int) -> None:
    """Write pass_network.png for one match."""
    cfg = load_config()
    d, least = ROOT / cfg["paths"]["outputs"] / str(match), cfg["charts"]["min_pair_passes"]
    positions, ball, events = (pd.read_parquet(d / f"{n}.parquet") for n in ("positions", "ball", "events"))
    possession = pd.read_parquet(d / "frame_stats.parquet", columns=["half", "frame", "possession"])
    pairs = links(classify(events, ball, positions, cfg["ball"]["status"]["dead"], cfg["video"]["fps"]))
    players = dots(positions, possession, pairs)

    for font in (ROOT / "web" / "fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": "Barlow Condensed", "font.weight": 500})
    fig, axes = plt.subplots(2, 2, figsize=(16, 12.4), facecolor=SURFACE)
    for row, team in zip(axes, "AB"):
        for half, ax in zip(cfg["halves"], row):
            mine = pairs[(pairs["half"] == half) & (pairs["team"] == team)]
            draw(ax, team, players[(players["half"] == half) & (players["team"] == team)], mine[mine["passes"] >= least])
            ax.set_title(f"Team {team}, {cfg['halves'][half]} half", color=INK, fontsize=21, weight="bold", loc="left")
            ax.set_title(f"{mine['passes'].sum()} completed passes", color=MUTED, fontsize=16, loc="right")
    fig.text(.02, .972, "Average formation and pass network", color=INK, fontsize=30, weight="bold", va="center")
    fig.text(.02, .939, f"Match {match}. Average positions while the team has the ball. Every team attacks to the right",
             color=MUTED, fontsize=17, va="center")
    keys = [Line2D([], [], color=MUTED, lw=width(n), label=f"{n} passes") for n in (least, 15, 30)]
    keys += [Line2D([], [], ls="", marker="o", ms=size(n) ** .5, mfc=MUTED, mec=SURFACE, label=f"{n} made and received")
             for n in (20, 100)]
    keys.append(Line2D([], [], ls="", marker="o", ms=11, mfc=PITCH, mec=MUTED, mew=2, label="Played part of the half"))
    fig.legend(handles=keys, loc="lower center", ncol=len(keys), frameon=False, labelcolor=INK, fontsize=15,
               handletextpad=.8, columnspacing=2.2)
    fig.subplots_adjust(left=.02, right=.98, top=.885, bottom=.065, wspace=.04, hspace=.1)
    path = d / "pass_network.png"
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    print(f"wrote {path.relative_to(ROOT)}: {pairs['passes'].sum()} passes between named teammates, "
          f"{(pairs['passes'] >= least).sum()} of {len(pairs)} pairs drawn")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=load_config()["matches"]["demo"])
    run(ap.parse_args().match)


if __name__ == "__main__":
    main()
