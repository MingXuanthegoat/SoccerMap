"""Stage 8: each player's totals from kickoff up to every frame -> player_stats.parquet.

One row per player on the pitch per frame. A total only holds what is known by that frame:
a completed pass and xT count once the next event has happened.
- distance (m): smoothed speed added up, top_speed (m/s): highest so far.
- passes (with high passes and crosses), passes_judged (outcome known), passes_completed_est.
- shots (with goals), tackles, blocks, xt_added (gains and losses).
- presses (estimate): see presses().
Events without a player_id are credited to nobody. Run stages 4 and 7 first.

    python -m src.player_stats --match 128057
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.match_stats import PASSES, SHOTS, classify

KEY = ["half", "frame"]


def presses(positions: pd.DataFrame, ball: pd.DataFrame, events: pd.DataFrame, possession: pd.DataFrame,
            cfg: dict) -> pd.DataFrame:
    """First frame of each press: half, frame, player_id. A heuristic.

    The carrier is the player of the last ball action, while play is live and the ball is within
    press_ball_m of them. An opposing outfielder presses while within press_radius_m of the
    carrier and closing in faster than press_closing_mps. Presses by one player less than
    press_join_s apart are one.
    """
    th = cfg["thresholds"]
    last = (events.drop_duplicates(KEY, keep="last")[[*KEY, "label", "player_id"]]
            .rename(columns={"player_id": "carrier"}).sort_values("frame"))
    last["carrier"] = last["carrier"].mask(last["label"] == "OUT")
    live = possession.loc[possession["possession"].notna(), KEY].sort_values("frame")
    c = pd.merge_asof(live, last, on="frame", by="half").dropna(subset="carrier")
    where = positions[[*KEY, "player_id", "team", "x_m", "y_m", "vx", "vy"]].rename(columns={"player_id": "carrier"})
    c = c.astype({"carrier": "int32"}).merge(where, on=[*KEY, "carrier"])
    c = c.merge(ball[[*KEY, "x_m", "y_m"]], on=KEY, suffixes=("", "_ball"))
    c = c[np.hypot(c["x_m"] - c["x_m_ball"], c["y_m"] - c["y_m_ball"]) < th["press_ball_m"]]

    p = positions.loc[positions["role"] == "player", [*KEY, "player_id", "team", "x_m", "y_m", "vx", "vy"]]
    p = p.merge(c, on=KEY, suffixes=("", "_c"))
    p = p[p["team"] != p["team_c"]]
    dx, dy = p["x_m"] - p["x_m_c"], p["y_m"] - p["y_m_c"]
    distance = np.hypot(dx, dy)
    closing = -((p["vx"] - p["vx_c"]) * dx + (p["vy"] - p["vy_c"]) * dy) / distance.clip(lower=.1)
    p = p[(distance < th["press_radius_m"]) & (closing > th["press_closing_mps"])].sort_values(["player_id", *KEY])
    gap = p.groupby(["player_id", "half"])["frame"].diff()
    return p.loc[gap.isna() | (gap > th["press_join_s"] * cfg["video"]["fps"]), [*KEY, "player_id"]]


def pass_lines(classified: pd.DataFrame, ball: pd.DataFrame) -> pd.DataFrame:
    """Each judged pass, turned so the passer's team attacks +x: half, known, player_id, x, y, x2, y2
    (metres), completed. It ends where the next event happens, the nearest the data has to a target."""
    xy = ball[[*KEY, "x_m", "y_m"]]
    p = classified[classified["label"].isin(PASSES) & classified["known"].notna() & classified["player_id"].notna()]
    p = p.merge(xy, on=KEY).merge(xy.rename(columns={"frame": "known", "x_m": "x2", "y_m": "y2"}), on=["half", "known"])
    flip = np.where(p["team_side"] == "left", 1, -1)   # the left side attacks +x
    for new, old, limit in (("x", "x_m", 52.5), ("y", "y_m", 34), ("x2", "x2", 52.5), ("y2", "y2", 34)):
        p[new] = (p[old] * flip).clip(-limit, limit)
    return p[["half", "known", "player_id", "x", "y", "x2", "y2", "completed"]]


def player_stats(match: int) -> pd.DataFrame:
    """Compute and write player_stats.parquet for one match."""
    cfg, t0 = load_config(), time.time()
    d, fps = ROOT / cfg["paths"]["outputs"] / str(match), cfg["video"]["fps"]
    positions, ball, events, threat = (pd.read_parquet(d / f"{n}.parquet")
                                       for n in ("positions", "ball", "events", "threat"))
    possession = pd.read_parquet(d / "frame_stats.parquet", columns=[*KEY, "possession"])
    ev = classify(events, ball, positions, cfg["ball"]["status"]["dead"], fps)

    def rows(which: pd.Series, when: str = "frame") -> pd.DataFrame:
        return ev.loc[which, ["half", when, "player_id"]].rename(columns={when: "frame"}).assign(value=1)

    is_pass = ev["label"].isin(PASSES)
    counted = {
        "passes": rows(is_pass),
        "passes_judged": rows(is_pass & ev["known"].notna(), "known"),
        "passes_completed_est": rows(ev["completed"], "known"),
        "shots": rows(ev["label"].isin(SHOTS)),
        "tackles": rows(ev["label"] == "PLAYER SUCCESSFUL TACKLE"),
        "blocks": rows(ev["label"] == "BALL PLAYER BLOCK"),
        "presses": presses(positions, ball, events, possession, cfg).assign(value=1),
        "xt_added": threat[["half", "counted_frame", "player_id", "xt"]].set_axis(
            ["half", "frame", "player_id", "value"], axis=1),
    }
    out = positions[["match_id", *KEY, "player_id", "speed"]].sort_values(["player_id", *KEY], ignore_index=True)
    speed = out.pop("speed").fillna(0)
    out["distance"] = (speed.astype(float) / fps).groupby(out["player_id"]).cumsum()
    out["top_speed"] = speed.groupby(out["player_id"]).cummax()
    when = out["half"].astype(np.int64) * 1_000_000 + out["frame"]   # one clock for both halves
    for name, c in counted.items():
        c = c.dropna(subset="player_id").sort_values(KEY)
        c_when = c["half"].astype(np.int64) * 1_000_000 + c["frame"].astype(np.int64)
        total = np.zeros(len(out))
        for player, at in out.groupby("player_id").indices.items():
            own = (c["player_id"] == player).to_numpy()
            sums = np.r_[0, c.loc[own, "value"].cumsum()]
            total[at] = sums[np.searchsorted(c_when[own], when.iloc[at], "right")]
        out[name] = total.astype(np.float32 if name == "xt_added" else np.int16)
    out = out.astype({"distance": np.float32}).sort_values([*KEY, "player_id"], ignore_index=True)
    path = d / "player_stats.parquet"
    out.to_parquet(path, index=False)
    print(f"wrote {path.relative_to(ROOT)}: {len(out):,} rows, {path.stat().st_size / 1e6:.1f} MB, "
          f"{time.time() - t0:.0f} s")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=load_config()["matches"]["demo"])
    player_stats(ap.parse_args().match)


if __name__ == "__main__":
    main()
