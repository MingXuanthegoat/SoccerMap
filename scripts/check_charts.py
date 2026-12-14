"""Check the pass network's numbers with a plain recount.

    python -m scripts.check_charts
"""
from __future__ import annotations

import argparse
from collections import Counter

import pandas as pd

from src.charts import dots, links
from src.config import ROOT, load_config
from src.match_stats import classify


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=cfg["matches"]["demo"])
    d = ROOT / cfg["paths"]["outputs"] / str(ap.parse_args().match)
    pos, ball, events, fs = (pd.read_parquet(d / f"{n}.parquet") for n in ("positions", "ball", "events", "frame_stats"))

    want, ev = Counter(), list(events.itertuples())
    for e, nxt in zip(ev, ev[1:]):
        if (e.label in ("PASS", "HIGH PASS", "CROSS") and nxt.half == e.half and nxt.team == e.team and nxt.label != "OUT"
                and not pd.isna(e.player_id) and not pd.isna(nxt.player_id) and e.player_id != nxt.player_id):
            want[(e.half, e.team, *sorted((e.player_id, nxt.player_id)))] += 1
    pairs = links(classify(events, ball, pos, cfg["ball"]["status"]["dead"], cfg["video"]["fps"]))
    assert {(r.half, r.team, r.p, r.q): r.passes for r in pairs.itertuples()} == dict(want)
    print(f"{sum(want.values())} passes over {len(want)} pairs match a plain recount")

    players = dots(pos, fs[["half", "frame", "possession"]], pairs)
    assert players["passes"].sum() == 2 * sum(want.values())
    for r in players.itertuples():
        own = set(fs.loc[(fs["half"] == r.half) & (fs["possession"] == r.team), "frame"])
        p = pos[(pos["half"] == r.half) & (pos["player_id"] == r.player_id) & pos["frame"].isin(own)]
        sign = 1 if p["team_side"].iloc[0] == "left" else -1
        assert abs(p["x_m"].mean() * sign - r.x) < 1e-2 and abs(p["y_m"].mean() * sign - r.y) < 1e-2, r
    print(f"{len(players)} average positions match; part of a half only: "
          f"{players.loc[~players['whole_half'], ['half', 'player_id']].to_numpy().tolist()}")
    assert players["player_id"].drop_duplicates().astype(str).str[-3:].is_unique, "two labels are the same"
    print(pairs.nlargest(5, "passes").to_string(index=False))


if __name__ == "__main__":
    main()
