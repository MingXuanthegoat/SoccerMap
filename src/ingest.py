"""Stage 2: raw JSON/npz -> outputs/<match>/positions_raw.parquet, ball.parquet, events.parquet.

GSR files are 2.7 GB each and are streamed with ijson (never json.load).

Team identity: the raw `team` field is a pitch side ("left"/"right") that swaps at half-time,
and player ids can change between halves. Each half, the side whose actions coincide with ball
status 1 is team "A"; the other side is "B". So `team` is stable across halves and matches the
provider's ball status codes (1 = A in possession, 2 = B in possession). Two matches (132877,
132831) have no possession codes: there "A" is the right side in the 1st half, and the 2nd half
is linked to it by player_id.

    python -m src.ingest --match 128057
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import ijson
import numpy as np
import pandas as pd

from src.config import ROOT, load_config, raw_path

SIDES = ["left", "right"]
TEAMS = ["A", "B"]
ROLES = ["player", "goalkeeper"]


def out_dir(match: int) -> Path:
    """outputs/<match>/, created if missing."""
    d = ROOT / load_config()["paths"]["outputs"] / str(match)
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- positions
def read_gsr_half(match: int, half: int) -> pd.DataFrame:
    """Stream one GSR half into a frame-level table of player positions.

    Returns columns: frame (1-based), player_id, team_side, role, x_m, y_m (metres).
    """
    frames, pids, sides, roles, xs, ys = [], [], [], [], [], []
    with open(raw_path("gsr", match, half), "rb") as f:
        for a in ijson.items(f, "annotations.item", use_float=True):
            if a["supercategory"] != "object":
                continue
            at, p = a["attributes"], a["bbox_pitch"]
            frames.append(int(a["image_id"][-6:]))
            pids.append(at["player_id"])
            sides.append(at["team"])
            roles.append(at["role"])
            xs.append(p["x_bottom_middle"])
            ys.append(p["y_bottom_middle"])
    return pd.DataFrame({
        "frame": np.asarray(frames, dtype=np.int32),
        "player_id": np.asarray(pids, dtype=np.int32),
        "team_side": pd.Categorical(sides, categories=SIDES),
        "role": pd.Categorical(roles, categories=ROLES),
        "x_m": np.asarray(xs, dtype=np.float32),
        "y_m": np.asarray(ys, dtype=np.float32),
    })


# ---------------------------------------------------------------- ball
def read_ball_half(match: int, half: int) -> pd.DataFrame:
    """Ball track for one half: frame, x_m, y_m (metres), status (provider code)."""
    z = np.load(raw_path("ball", match, half), allow_pickle=False)
    return pd.DataFrame({
        "frame": z["frame"].astype(np.int32),
        "x_m": z["x"].astype(np.float32),
        "y_m": z["y"].astype(np.float32),
        "status": z["status"].astype(np.int8),
    })


# ---------------------------------------------------------------- events
def read_events(match: int) -> pd.DataFrame:
    """All ball action events for a match, exact duplicates dropped.

    Returns columns: half, frame, label, event_side (raw `team`), player_id (nullable).
    """
    with open(raw_path("bas", match), encoding="utf-8") as f:
        actions = json.load(f)["actions"]  # ~400 KB, safe to load whole
    ev = pd.DataFrame(actions)
    n_raw = len(ev)
    ev = ev.drop_duplicates().reset_index(drop=True)
    print(f"events: {n_raw} raw, {n_raw - len(ev)} exact duplicates dropped")
    return pd.DataFrame({
        "half": ev["gameTime"].str.split(" - ").str[0].astype(np.int8),
        "frame": ev["frame"].astype(np.int32),
        "label": ev["label"].astype("category"),
        "event_side": ev["team"],
        "player_id": pd.to_numeric(ev.get("player_id"), errors="coerce").astype("Int32"),
    })


# ---------------------------------------------------------------- team identity
def team_a_side(events_half: pd.DataFrame, ball_half: pd.DataFrame, half: int) -> str | None:
    """Side ('left'/'right') that is team A in this half, or None without possession codes.

    Team A is the side whose PASS/DRIVE events have ball status 1 a few frames later
    (ball.status_lag_frames): at the event frame itself the status often still shows the
    team that just lost the ball. Raises if the evidence is weak (< 90 % agreement), which
    would mean the status codes do not mean what we think in this half.
    """
    lag = load_config()["ball"]["status_lag_frames"]
    status = ball_half.set_index("frame")["status"]
    ev = events_half[events_half["label"].isin(["PASS", "DRIVE"])]
    st = status.reindex(ev["frame"] + lag).to_numpy()
    in_poss = np.isin(st, [1, 2])
    if not in_poss.any():
        return None
    sides, st = ev["event_side"].to_numpy()[in_poss], st[in_poss]
    votes = {s: int(((sides == s) & (st == 1)).sum() + ((sides != s) & (st == 2)).sum()) for s in SIDES}
    best = max(votes, key=votes.get)
    agree = votes[best] / len(st)
    print(f"half {half}: team A = '{best}' side ({agree:.1%} of {len(st)} PASS/DRIVE events agree with ball status)")
    if agree < 0.9:
        raise ValueError(f"half {half}: ball status agrees with only {agree:.1%} of events")
    return best


def linked_a_side(pos: pd.DataFrame, earlier: pd.DataFrame, half: int) -> str:
    """Side of team A in this half, from players already named in the earlier half."""
    team = earlier.drop_duplicates("player_id").set_index("player_id")["team"].astype(str)
    now = pos.drop_duplicates("player_id")
    now = now[now["player_id"].isin(team.index)]
    is_a = now["player_id"].map(team) == "A"
    side, other = now["team_side"].astype(str), {"left": "right", "right": "left"}
    votes = set(side.where(is_a, side.map(other)))
    if len(votes) != 1:
        raise ValueError(f"half {half}: {len(now)} shared players point to {votes or 'no side'} as team A")
    a_side = votes.pop()
    print(f"half {half}: no possession codes; team A = '{a_side}' side (all {len(now)} shared players agree)")
    return a_side


def side_to_team(side: pd.Series, a_side: str) -> pd.Categorical:
    """Map pitch side to stable team label given which side is team A."""
    return pd.Categorical(np.where(side.astype(str) == a_side, "A", "B"), categories=TEAMS)


# ---------------------------------------------------------------- main
def ingest(match: int) -> None:
    fps = load_config()["video"]["fps"]
    halves = list(load_config()["halves"])
    events = read_events(match)

    pos_parts, ball_parts, ev_parts = [], [], []
    for half in halves:
        t0 = time.time()
        pos = read_gsr_half(match, half)
        print(f"half {half}: {len(pos):,} position rows streamed in {time.time() - t0:.0f} s")
        ball = read_ball_half(match, half)
        ev = events[events["half"] == half].copy()

        a_side = team_a_side(ev, ball, half)
        if a_side is None and pos_parts:
            a_side = linked_a_side(pos, pos_parts[0], half)
        elif a_side is None:
            a_side = "right"
            print(f"half {half}: no possession codes; calling the 'right' side team A")
        pos["team"] = side_to_team(pos["team_side"], a_side)

        # Event side: use the actor's GSR side where the player is known (fixes OUT events,
        # whose raw `team` is often the team awarded the restart); else keep the raw side.
        gsr_side = pos.drop_duplicates("player_id").set_index("player_id")["team_side"].astype(str)
        mapped = ev["player_id"].map(gsr_side)
        changed = mapped.notna() & (mapped != ev["event_side"])
        print(f"half {half}: {int(changed.sum())} event sides corrected from GSR "
              f"({ev.loc[changed, 'label'].astype(str).value_counts().to_dict()})")
        ev["team_side"] = pd.Categorical(mapped.fillna(ev["event_side"]), categories=SIDES)
        ev["team"] = side_to_team(ev["team_side"], a_side)

        for df in (pos, ball, ev):
            df.insert(0, "match_id", np.int32(match))
            if "half" not in df:
                df.insert(1, "half", np.int8(half))
        pos.insert(3, "t_sec", ((pos["frame"] - 1) / fps).astype(np.float32))

        pos_parts.append(pos)
        ball_parts.append(ball)
        ev_parts.append(ev)

    positions = pd.concat(pos_parts, ignore_index=True)[
        ["match_id", "half", "frame", "t_sec", "player_id", "team", "team_side", "role", "x_m", "y_m"]]
    positions = positions.sort_values(["half", "frame", "player_id"], ignore_index=True)
    ball = pd.concat(ball_parts, ignore_index=True)[["match_id", "half", "frame", "x_m", "y_m", "status"]]
    events_out = pd.concat(ev_parts, ignore_index=True)[
        ["match_id", "half", "frame", "label", "team", "team_side", "player_id"]]
    events_out = events_out.sort_values(["half", "frame"], kind="stable", ignore_index=True)

    d = out_dir(match)
    # positions_raw: on the 1.05 x 0.68 m grid, no velocity. smooth.py turns it into positions.parquet.
    for name, df in (("positions_raw", positions), ("ball", ball), ("events", events_out)):
        path = d / f"{name}.parquet"
        df.to_parquet(path, index=False)
        print(f"wrote {path.relative_to(ROOT)}: {len(df):,} rows, {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=load_config()["matches"]["demo"])
    args = ap.parse_args()
    ingest(args.match)


if __name__ == "__main__":
    main()
