"""Stage 7: expected threat (xT) per ball action and momentum per frame.

xT = the chance of a shot after an action minus the chance before it, both from the full model
of stage 6. "Before" is the model's guess at the action. "After" depends on the next event:
- the same team acts again: the model's guess there;
- the same team shoots or scores: 1;
- the other team acts, the ball goes out, nothing happens for shot_model.possession_gap_s
  seconds, or the half ends: 0.
Shots and goals get no xT of their own: the action just before them has the credit.

Momentum = each team's sum of xT gains over the last momentum.window_s seconds. Losses are left
out: every attack ends at 0 unless it brings a shot, so with them a good attack would cancel out.
A gain counts from the frame of the next event, when its outcome is known. Each half starts at 0.

Writes threat.parquet and adds momentum_a, momentum_b to frame_stats.parquet (run stage 4 first).

    python -m src.threat --match 128057
"""
from __future__ import annotations

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.train_shot_model import MODELS, model_dir


def add_threat(events: pd.DataFrame, before: pd.Series, half_end: pd.Series, shot_labels: list[str],
               gap_frames: int) -> pd.DataFrame:
    """One row per scored action: before, after, xt (0 to 1) and counted_frame.

    before is the model's guess by event row number (none for SHOT, GOAL and OUT). half_end is the
    last frame by half. Expects events in match order.
    """
    ev = events.astype({"label": str, "team": str}).rename_axis("event").reset_index()
    ev["before"] = ev["event"].map(before)
    following = ev.groupby("half")[["team", "label", "frame", "before"]].shift(-1)
    same = following["team"] == ev["team"]
    plays_on = (same & following["before"].notna() & (following["frame"] - ev["frame"] < gap_frames))
    ev["after"] = following["before"].where(plays_on, 0.0)
    ev.loc[same & following["label"].isin(shot_labels), "after"] = 1.0
    ev["xt"] = ev["after"] - ev["before"]
    ev["counted_frame"] = following["frame"].fillna(ev["half"].map(half_end)).astype(int)
    return ev.loc[ev["before"].notna(), ["match_id", "event", "half", "frame", "label", "team",
                                         "player_id", "before", "after", "xt", "counted_frame"]]


def momentum(threat: pd.DataFrame, team: str, half: int, frames: int, window: int) -> np.ndarray:
    """Sum of one team's xT gains counted in the last window frames, for frames 1..frames of a half."""
    t = threat[(threat["team"] == team) & (threat["half"] == half)]
    total = np.cumsum(np.bincount(t["counted_frame"], t["xt"].clip(lower=0), frames + 1))
    return (total - np.r_[np.zeros(window), total][:frames + 1])[1:]


def run(match: int) -> None:
    """Write threat.parquet and the momentum columns for one match."""
    cfg = load_config()
    fps, out = cfg["video"]["fps"], ROOT / cfg["paths"]["outputs"]
    d = out / str(match)
    f = pd.read_parquet(out / "features.parquet", filters=[("match_id", "==", match)])
    before = pd.Series(lgb.Booster(model_file=model_dir() / "shot_full.txt").predict(f[MODELS["full"]]),
                       index=f["event"])
    stats = pd.read_parquet(d / "frame_stats.parquet")   # one row per frame, by half and frame
    half_end = stats.groupby("half")["frame"].max()
    model = cfg["shot_model"]
    threat = add_threat(pd.read_parquet(d / "events.parquet"), before, half_end, model["shot_labels"],
                        model["possession_gap_s"] * fps)
    if len(threat) != len(f):
        raise ValueError("features.parquet and events.parquet do not match: rerun stage 5")
    threat.to_parquet(d / "threat.parquet", index=False)

    for team in "AB":
        stats[f"momentum_{team.lower()}"] = np.concatenate(
            [momentum(threat, team, h, n, cfg["momentum"]["window_s"] * fps) for h, n in half_end.items()]
        ).astype(np.float32)
    stats.to_parquet(d / "frame_stats.parquet", index=False)
    print(f"wrote threat.parquet ({len(threat):,} actions) and momentum for {len(stats):,} frames")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=load_config()["matches"]["demo"])
    run(ap.parse_args().match)


if __name__ == "__main__":
    main()
