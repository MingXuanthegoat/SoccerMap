"""Compare the ingest and smooth tables of all matches side by side, one column per match.

    python -m scripts.check_all_matches                  # every match in config.yaml
    python -m scripts.check_all_matches --match 117092   # one match

Reads outputs/<match>/ only and writes nothing. Ends with a list of problems per match.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import ROOT, load_config

TABLES = ["positions_raw", "ball", "events", "positions"]


def status_agreement(events: pd.DataFrame, ball: pd.DataFrame, codes: dict[str, int],
                     lag: int) -> dict[int, float]:
    """Per half, % of PASS/DRIVE events whose team matches the ball status lag frames later
    (1 = A, 2 = B). Empty for matches without possession codes.

    Ingest named the teams with this same signal, so a high value shows a clear signal, not
    independent proof. team_switches is the independent check.
    """
    ev = events[events["label"].isin(["PASS", "DRIVE"])]
    ev = ev.assign(frame=ev["frame"] + lag).merge(
        ball[["half", "frame", "status"]], on=["half", "frame"])
    ev["status_team"] = ev["status"].map({codes["team_a"]: "A", codes["team_b"]: "B"})
    ev = ev[ev["status_team"].notna()]
    same = ev["team"].astype(str) == ev["status_team"]
    return (100 * same.groupby(ev["half"]).mean()).to_dict()


def team_switches(raw: pd.DataFrame) -> tuple[int, int]:
    """(players seen in both halves, how many of them are not on one single team)."""
    seen = raw[["half", "player_id", "team"]].drop_duplicates()
    per_player = seen.groupby("player_id").agg(halves=("half", "nunique"), teams=("team", "nunique"))
    both = per_player[per_player["halves"] == 2]
    return len(both), int((both["teams"] > 1).sum())


def keepers_swap_ends(raw: pd.DataFrame) -> bool:
    """True if the teams' goalkeepers stand at opposite ends, and swap ends at half-time."""
    gk = raw[raw["role"] == "goalkeeper"]
    x = gk.groupby([gk["half"], gk["team"].astype(str)])["x_m"].mean().unstack()
    if x.shape != (2, 2) or x.isna().any(axis=None):
        return False
    return bool((x["A"] * x["B"] < 0).all() and x["A"].iloc[0] * x["A"].iloc[1] < 0)


def check_match(d: Path, codes: dict[str, int], lag: int) -> tuple[dict, list[str]]:
    """Figures for one match's tables, and the problems found in them."""
    raw, ball, events, pos = (pd.read_parquet(d / f"{n}.parquet") for n in TABLES)
    per_frame = raw.groupby(["half", "frame"]).size()
    agree = status_agreement(events, ball, codes, lag)
    both, switched = team_switches(raw)
    swap = keepers_swap_ends(raw)
    duplicates = int(raw.duplicated(["half", "frame", "player_id"]).sum())
    missing = int(raw.isna().sum().sum())
    no_speed = int(pos["speed"].isna().sum())
    top = pos.groupby("player_id")["speed"].max()
    team = events["team"].astype(str)
    goals = team[events["label"] == "GOAL"].value_counts()
    shots = team[events["label"].isin(["SHOT", "GOAL"])].value_counts()

    figures = {
        "position rows": f"{len(raw):,}",
        "ball rows (frames)": f"{len(ball):,}",
        "frames without players": len(ball) - len(per_frame),
        "events": f"{len(events):,}",
        "events without player": int(events["player_id"].isna().sum()),
        "frames with 22 players %": f"{100 * (per_frame == 22).mean():.1f}",
        "players per frame": f"{per_frame.min()}-{per_frame.max()}",
        "duplicate rows": duplicates,
        "missing values": missing,
        "status agrees, 1st half %": f"{agree.get(1, float('nan')):.1f}",
        "status agrees, 2nd half %": f"{agree.get(2, float('nan')):.1f}",
        "players in both halves": both,
        "  of them, changed team": switched,
        "keepers swap ends": "yes" if swap else "NO",
        "shots A-B (with goals)": f"{shots.get('A', 0)}-{shots.get('B', 0)}",
        "goals A-B": f"{goals.get('A', 0)}-{goals.get('B', 0)}",
        "x range (m)": f"{raw['x_m'].min():.0f} to {raw['x_m'].max():.0f}",
        "y range (m)": f"{raw['y_m'].min():.0f} to {raw['y_m'].max():.0f}",
        "rows without speed": f"{no_speed:,}",
        "rows without speed %": f"{100 * no_speed / len(pos):.3f}",
        "median top speed (m/s)": f"{top.median():.1f}",
        "highest top speed (m/s)": f"{top.max():.1f}",
    }
    tests = {
        "duplicate rows": duplicates > 0,
        "missing values in positions_raw": missing > 0,
        "more than 22 players in a frame": per_frame.max() > 22,
        "a half is missing": raw["half"].nunique() != 2 or ball["half"].nunique() != 2,
        "no player in both halves, so team names are unproven": both == 0,
        "players change team at half-time": switched > 0,
        "goalkeepers do not swap ends": not swap,
        "smoothing changed the number of rows": len(pos) != len(raw),
    }
    return figures, [name for name, failed in tests.items() if failed]


def main() -> None:
    cfg = load_config()
    split = {m: name for name in ("train", "validation", "test") for m in cfg["matches"][name]}
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, help="one match id (default: all in config)")
    a = ap.parse_args()

    columns, problems = {}, {}
    for match in [a.match] if a.match else split:
        d = ROOT / cfg["paths"]["outputs"] / str(match)
        absent = [n for n in TABLES if not (d / f"{n}.parquet").exists()]
        if absent:
            problems[match] = [f"no {n}.parquet" for n in absent]
            continue
        figures, problems[match] = check_match(d, cfg["ball"]["status"], cfg["ball"]["status_lag_frames"])
        columns[match] = {"split": split.get(match, "-"), **figures}

    if columns:
        print(pd.DataFrame(columns).to_string())
    print("\n== problems ==")
    for match, found in problems.items():
        print(f"{match}: {'; '.join(found) or 'none'}")


if __name__ == "__main__":
    main()
