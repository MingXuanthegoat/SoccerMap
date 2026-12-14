"""Check player_stats.parquet: plain recount at random moments, and the final table.

    python -m scripts.check_player_stats
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import pandas as pd

from src.config import ROOT, load_config

PASSES = ("PASS", "HIGH PASS", "CROSS")


def recount(ev: list, xt: pd.DataFrame, half: int, frame: int) -> dict[str, Counter]:
    """Player totals from the events up to this frame, one by one. Shares no code with src."""
    c = {k: Counter() for k in ("passes", "passes_judged", "passes_completed_est", "shots", "tackles", "blocks", "xt_added")}
    for i, e in enumerate(ev):
        if (e.half, e.frame) > (half, frame):
            break
        if pd.isna(e.player_id):
            continue
        c["shots"][e.player_id] += e.label in ("SHOT", "GOAL")
        c["tackles"][e.player_id] += e.label == "PLAYER SUCCESSFUL TACKLE"
        c["blocks"][e.player_id] += e.label == "BALL PLAYER BLOCK"
        if e.label in PASSES:
            c["passes"][e.player_id] += 1
            nxt = ev[i + 1] if i + 1 < len(ev) else None
            if nxt and nxt.half == e.half and nxt.frame <= (frame if half == e.half else 10 ** 9):
                c["passes_judged"][e.player_id] += 1
                c["passes_completed_est"][e.player_id] += nxt.team == e.team and nxt.label != "OUT"
    for r in xt[(xt["half"] < half) | ((xt["half"] == half) & (xt["counted_frame"] <= frame))].itertuples():
        if not pd.isna(r.player_id):
            c["xt_added"][r.player_id] += r.xt
    return c


def count_presses(pos: pd.DataFrame, ball: pd.DataFrame, ev: list, fs: pd.DataFrame, half: int, start: int,
                  stop: int, th: dict, fps: int) -> Counter:
    """Presses from start to stop, frame by frame."""
    frames = {f: g for f, g in pos[(pos["half"] == half) & pos["frame"].between(start, stop)].groupby("frame")}
    balls = {b.frame: b for b in ball[(ball["half"] == half) & ball["frame"].between(start, stop)].itertuples()}
    live = set(fs.loc[(fs["half"] == half) & fs["possession"].notna(), "frame"])
    out, last_seen, in_half = Counter(), {}, [e for e in ev if e.half == half]
    for f in range(start, stop + 1):
        past = [e for e in in_half if e.frame <= f]
        if f not in live or not past or past[-1].label == "OUT" or pd.isna(past[-1].player_id):
            continue
        rows = {p.player_id: p for p in frames[f].itertuples()}
        c, b = rows.get(past[-1].player_id), balls[f]
        if c is None or ((c.x_m - b.x_m) ** 2 + (c.y_m - b.y_m) ** 2) ** .5 >= th["press_ball_m"]:
            continue
        for p in rows.values():
            gap = np.array([p.x_m - c.x_m, p.y_m - c.y_m], float)
            far = np.linalg.norm(gap)
            closing = -np.dot([p.vx - c.vx, p.vy - c.vy], gap) / max(far, .1)
            if p.role == "player" and p.team != c.team and far < th["press_radius_m"] and closing > th["press_closing_mps"]:
                out[p.player_id] += f - last_seen.get(p.player_id, -10 ** 9) > th["press_join_s"] * fps
                last_seen[p.player_id] = f
    return out


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=cfg["matches"]["demo"])
    d, fps = ROOT / cfg["paths"]["outputs"] / str(ap.parse_args().match), cfg["video"]["fps"]
    s, pos, ball, events, xt, fs = (pd.read_parquet(d / f"{n}.parquet") for n in
                                    ("player_stats", "positions", "ball", "events", "threat", "frame_stats"))
    assert len(s) == len(pos) and not s.isna().any().any()
    ev = list(events.itertuples())
    rng = np.random.default_rng(0)
    moments = [(h, int(rng.integers(1, n))) for h, n in fs.groupby("half")["frame"].max().items() for _ in range(20)]
    for half, frame in moments:
        want = recount(ev, xt, half, frame)
        for r in s[(s["half"] == half) & (s["frame"] == frame)].itertuples():
            for k, c in want.items():
                assert abs(getattr(r, k) - c[r.player_id]) < 1e-3, (half, frame, r.player_id, k)
    print(f"event counts and xT of every player match a plain recount at {len(moments)} random moments")

    for half, start in ((1, 20000), (2, 45000)):   # 4 minutes each, starting clear of any press
        stop = start + 6000
        got = {f: s[(s["half"] == half) & (s["frame"] == f)].set_index("player_id")["presses"] for f in (start - 1, stop)}
        want = count_presses(pos, ball, ev, fs, half, start, stop, cfg["thresholds"], fps)
        both = got[stop].index.intersection(got[start - 1].index)
        off = {p: int(got[stop][p] - got[start - 1][p]) - want[p] for p in both}
        assert all(v == 0 for v in off.values()), (half, {k: v for k, v in off.items() if v})
        print(f"half {half}, frames {start}-{stop}: {sum(want.values())} presses match a frame-by-frame recount")

    moving = pos.assign(m=pos["speed"].fillna(0) / fps).groupby("player_id").agg(m=("m", "sum"), top=("speed", "max"))
    end = s.groupby("player_id").last()
    assert np.allclose(end["distance"], moving["m"], rtol=1e-3) and np.allclose(end["top_speed"], moving["top"])
    who = pos.groupby("player_id").agg(team=("team", "first"), role=("role", "first"), minutes=("frame", "size"))
    who["minutes"] = (who["minutes"] / fps / 60).round()
    print("\n", who.join(end.drop(columns=["match_id", "half", "frame"])).sort_values(["team", "minutes"]).round(2).to_string())
    print("\nteam totals\n", end.join(who["team"]).groupby("team", observed=True)[["passes", "shots", "tackles", "blocks", "presses", "xt_added"]].sum().round(1).to_string())


if __name__ == "__main__":
    main()
