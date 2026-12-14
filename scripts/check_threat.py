"""Check threat.parquet and momentum: plain recount, no peeking ahead, totals and a picture.

    python -m scripts.check_threat
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.threat import add_threat


def recount_xt(ev: list, before: dict[int, float], gap_s: float, fps: int) -> dict[int, float]:
    """Event by event, sharing no code with src.threat."""
    out = {}
    for i, e in enumerate(ev):
        if i not in before:
            continue
        after, nxt = 0.0, ev[i + 1] if i + 1 < len(ev) else None
        if nxt and nxt.half == e.half and nxt.team == e.team:
            if nxt.label in ("SHOT", "GOAL"):
                after = 1.0
            elif nxt.label != "OUT" and (nxt.frame - e.frame) / fps < gap_s:
                after = before[i + 1]
        out[i] = after - before[i]
    return out


def plot(fs: pd.DataFrame, events: pd.DataFrame, fps: int, path) -> None:
    """A minus B through the match, with shots and goals."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharey=True)
    for half, ax in enumerate(axes, 1):
        s = fs[fs["half"] == half]
        x, y = s["frame"] / fps / 60, s["momentum_a"] - s["momentum_b"]
        ax.fill_between(x, y.clip(lower=0), color="tab:red", alpha=.5, label="team A on top")
        ax.fill_between(x, y.clip(upper=0), color="tab:blue", alpha=.5, label="team B on top")
        for e in events[(events["half"] == half) & events["label"].isin(["SHOT", "GOAL"])].itertuples():
            goal, colour = e.label == "GOAL", "tab:red" if e.team == "A" else "tab:blue"
            ax.plot(e.frame / fps / 60, 3.3 if e.team == "A" else -3.3, "*" if goal else ".", color=colour,
                    ms=16 if goal else 8)
        ax.axhline(0, color="grey", lw=1)
        ax.set(title=f"Half {half}", ylabel="Momentum, A minus B", ylim=(-3.8, 3.8))
    axes[0].legend(loc="upper left")
    axes[1].set_xlabel("Minutes into the half (dots: shots, stars: goals)")
    fig.tight_layout()
    fig.savefig(path, dpi=90)


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=cfg["matches"]["demo"])
    match, fps, gap_s = ap.parse_args().match, cfg["video"]["fps"], cfg["shot_model"]["possession_gap_s"]
    d = ROOT / cfg["paths"]["outputs"] / str(match)
    events, t, fs = (pd.read_parquet(d / f"{n}.parquet") for n in ("events", "threat", "frame_stats"))
    before = dict(zip(t["event"], t["before"]))

    want = recount_xt(list(events.itertuples()), before, gap_s, fps)
    assert all(abs(want[r.event] - r.xt) < 1e-9 for r in t.itertuples()) and len(want) == len(t)
    print(f"xT of all {len(t):,} actions matches a plain recount")

    window, labels = cfg["momentum"]["window_s"] * fps, cfg["shot_model"]["shot_labels"]
    half_end = fs.groupby("half")["frame"].max()
    for r in fs.sample(300, random_state=0).itertuples():
        # Only events up to this frame exist: the last known action must not count yet
        known = events[(events["half"] < r.half) | ((events["half"] == r.half) & (events["frame"] <= r.frame))]
        seen = pd.Series({k: v for k, v in before.items() if k < len(known)}, dtype=float)
        past = add_threat(known, seen, half_end, labels, gap_s * fps)
        for team, got in (("A", r.momentum_a), ("B", r.momentum_b)):
            total = sum(max(p.xt, 0) for p in past.itertuples()
                        if p.half == r.half and p.team == team and r.frame - window < p.counted_frame <= r.frame)
            assert abs(total - got) < 1e-4, (r.half, r.frame, team, total, got)
    print("momentum at 300 random frames matches a plain sum with all later events deleted")

    print("\n== xT per team ==")
    print(t.groupby("team")["xt"].agg(actions="size", net="sum", gains=lambda x: x.clip(lower=0).sum()).round(1))
    print("\n== average xT by action ==")
    print(t.groupby("label")["xt"].agg(["size", "mean"]).sort_values("mean").round(3).to_string())
    lead = fs["momentum_a"] - fs["momentum_b"]
    print(f"\nA minus B runs from {lead.min():.2f} to {lead.max():.2f}; web.momentum_scale is "
          f"{cfg['web']['momentum_scale']}")
    plot(fs, events, fps, d / "check_threat.png")
    print(f"saved {(d / 'check_threat.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
