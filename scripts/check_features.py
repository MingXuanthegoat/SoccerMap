"""Check outputs/features.parquet: counts, plain recounts, no peeking ahead, and a picture.

    python -m scripts.check_features
"""
from __future__ import annotations

import contextlib
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.features import BALL_FEATURES, TRACKING_FEATURES, build, load_tables

FEATURES = BALL_FEATURES + TRACKING_FEATURES
SAMPLE = 60   # rows per match recomputed the slow way


def recount_labels(ev: list, ball: dict, horizon: int) -> dict[int, bool]:
    """Event by event, sharing no code with src.features."""
    out = {}
    for i, e in enumerate(ev):
        found = False
        for later in ev[i + 1:]:
            if later.half != e.half or later.frame > e.frame + horizon:
                break
            x = ball[later.half, later.frame][0]
            own_half = x < 0 if later.team_side == "left" else x > 0
            found |= later.team == e.team and later.label in ("SHOT", "GOAL") and not own_half
        out[i] = found
    return out


def recount_win(ev: list, fps: int, gap_s: float) -> list[float]:
    """Seconds since the spell on the ball began, event by event, sharing no code with src.features."""
    out, start, last = [], 0, None
    for e in ev:
        if (last is None or last.half != e.half or last.team != e.team or last.label == "OUT"
                or e.label in ("THROW IN", "FREE KICK") or (e.frame - last.frame) / fps >= gap_s):
            start = e.frame
        out.append((e.frame - start) / fps)
        last = e
    return out


def inside(p: tuple, a: tuple, b: tuple, c: tuple) -> bool:
    """Is p in triangle abc (edges included)?"""
    s = [(q[0] - r[0]) * (p[1] - r[1]) - (q[1] - r[1]) * (p[0] - r[0]) for r, q in ((a, b), (b, c), (c, a))]
    return min(s) >= -1e-4 or max(s) <= 1e-4


def recount_tracking(row, event, ball: dict, players: pd.DataFrame) -> tuple[int, float, int]:
    """Defenders in the way, nearest defender (m), attackers ahead: in raw pitch coordinates."""
    bx, by = ball[row.half, row.frame]
    bx, by = min(max(bx, -52.5), 52.5), min(max(by, -34), 34)
    sign = 1 if event.team_side == "left" else -1
    goal, way, near, ahead = 52.5 * sign, 0, np.inf, 0
    for p in players.itertuples():
        if p.role == "goalkeeper":
            continue
        if p.team != row.team:
            near = min(near, ((p.x_m - bx) ** 2 + (p.y_m - by) ** 2) ** .5)
            way += bx != goal and inside((p.x_m, p.y_m), (bx, by), (goal, -3.66), (goal, 3.66))
        elif (pd.isna(row.player_id) or p.player_id != row.player_id) and (p.x_m - bx) * sign > 0:
            ahead += 1
    return way, near, ahead


def check_match(f: pd.DataFrame, match: int, cfg: dict) -> None:
    """Recount one match's labels and a sample of its features."""
    events, ball, pos = load_tables(match)
    xy = {(b.half, b.frame): (b.x_m, b.y_m) for b in ball.itertuples()}
    ev = list(events.itertuples())
    labels = recount_labels(ev, xy, cfg["shot_model"]["label_horizon_s"] * cfg["video"]["fps"])
    assert all(labels[r.event] == r.shot_10s for r in f.itertuples()), f"{match}: labels differ"
    win = recount_win(ev, cfg["video"]["fps"], cfg["shot_model"]["possession_gap_s"])
    assert all(abs(win[r.event] - r.time_since_win) < 1e-3 for r in f.itertuples()), f"{match}: time_since_win differs"

    sample = f.sample(SAMPLE, random_state=0)
    frames = {k: g for k, g in pos.merge(sample[["half", "frame"]].drop_duplicates()).groupby(["half", "frame"])}
    for i, r in enumerate(sample.itertuples()):
        way, near, ahead = recount_tracking(r, ev[r.event], xy, frames[r.half, r.frame])
        assert (way, ahead) == (r.defenders_in_way, r.attackers_ahead), (match, r.event, way, ahead)
        assert abs(near - r.nearest_defender) < 1e-3, (match, r.event)
        if i < 15:   # rebuild with everything after this event deleted: the features must not move
            past = [t[(t["half"] < r.half) | ((t["half"] == r.half) & (t["frame"] <= r.frame))]
                    for t in (ball, pos)]
            with contextlib.redirect_stdout(io.StringIO()):
                again = build(events.iloc[:r.event + 1], *past, cfg).iloc[-1]
            assert again["event"] == r.event
            for c in FEATURES:
                a, b = again[c], getattr(r, c)
                assert a == b or (pd.isna(a) and pd.isna(b)), (match, r.event, c, a, b)


def plot(f: pd.DataFrame, cfg: dict) -> None:
    """Six rows from the validation matches, half of them leading to a shot."""
    v = f[(f["split"] == "validation") & (f["ball_x"] > 15)]
    rows = pd.concat([v[v["shot_10s"]].sample(3, random_state=3), v[~v["shot_10s"]].sample(3, random_state=3)])
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5))
    for ax, r in zip(axes.flat, rows.itertuples()):
        events, _, pos = load_tables(r.match_id)
        sign = 1 if events.loc[r.event, "team_side"] == "left" else -1
        p = pos[(pos["half"] == r.half) & (pos["frame"] == r.frame)]
        for own, colour in ((True, "tab:red"), (False, "tab:blue")):
            q = p[(p["team"] == r.team) == own]
            keeper = q["role"] == "goalkeeper"
            for mask, marker in ((~keeper, "o"), (keeper, "s")):
                ax.scatter(q["x_m"][mask] * sign, q["y_m"][mask] * sign, c=colour, marker=marker, s=40)
        ax.fill([r.ball_x, 52.5, 52.5], [r.ball_y, -3.66, 3.66], color="gold", alpha=.35)
        ax.plot(r.ball_x, r.ball_y, "k*", ms=13)
        ax.axvline(52.5 - r.def_line_height, color="tab:blue", ls="--", lw=1)
        ax.plot([-52.5, 52.5, 52.5, -52.5, -52.5], [-34, -34, 34, 34, -34], "grey", lw=1)
        ax.set(xlim=(-10, 55), ylim=(36, -36), aspect="equal")
        ax.set_title(f"{r.match_id} {r.action}, shot in 10 s: {'YES' if r.shot_10s else 'no'}\n"
                     f"{r.goal_distance:.0f} m, {np.degrees(r.goal_angle):.0f} deg, won {r.time_since_win:.0f} s ago | "
                     f"in way {r.defenders_in_way:.0f}, nearest {r.nearest_defender:.1f} m, ahead {r.attackers_ahead:.0f}, "
                     f"line {r.def_line_height:.0f} m", fontsize=9)
    fig.suptitle("Acting team red, attacking right; defenders blue; squares keepers; star ball; dashes defensive line")
    fig.tight_layout()
    out = ROOT / cfg["paths"]["outputs"] / "check_features.png"
    fig.savefig(out, dpi=80)
    print(f"saved {out.relative_to(ROOT)}")


def main() -> None:
    cfg = load_config()
    f = pd.read_parquet(ROOT / cfg["paths"]["outputs"] / "features.parquet")
    g = f.groupby(["split", "match_id"], sort=False)
    t = pd.DataFrame({"rows": g.size(), "shot_10s": g["shot_10s"].sum(),
                      "share %": (100 * g["shot_10s"].mean()).round(1),
                      "rows with a gap": g[FEATURES].apply(lambda d: int(d.isna().any(axis=1).sum()))})
    print(t.to_string())
    print("\n== feature ranges ==")
    print(f[FEATURES].describe().loc[["min", "50%", "max"]].round(2).T.to_string())
    print("\n== missing ==\n", f[FEATURES].isna().sum()[lambda s: s > 0].to_dict())
    for match, rows in f.groupby("match_id"):
        check_match(rows, match, cfg)
    print(f"all {len(f):,} labels and times since winning the ball match a plain recount; {SAMPLE} rows per match match a slow recount of "
          "the tracking counts; 15 per match are unchanged when the future is deleted")
    plot(f, cfg)


if __name__ == "__main__":
    main()
