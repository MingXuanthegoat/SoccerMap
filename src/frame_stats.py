"""Stage 4: possession, team shape and pitch control -> frame_stats.parquet (25 fps).

One row per video frame. Columns ending in _a / _b belong to the stable teams A and B.
Momentum is added in stage 7 (src.threat).

    python -m src.frame_stats --match 128057
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from src.config import ROOT, load_config
from src.pitch_control import pitch_control
from src.possession import possession
from src.shape import team_shape

KEY = ["half", "frame"]


def frame_stats(match: int) -> pd.DataFrame:
    """Compute all per-frame stats for one match and write frame_stats.parquet."""
    cfg = load_config()
    d = ROOT / cfg["paths"]["outputs"] / str(match)
    positions = pd.read_parquet(d / "positions.parquet")
    ball = pd.read_parquet(d / "ball.parquet")
    events = pd.read_parquet(d / "events.parquet")
    length_m, width_m = cfg["pitch"]["length_m"], cfg["pitch"]["width_m"]

    t0 = time.time()
    out = ball[["match_id", *KEY]].sort_values(KEY, ignore_index=True)
    stats = [
        possession(events, ball, positions, cfg["possession"]["stop_labels"],
                   cfg["ball"]["status"]["dead"]),
        team_shape(positions, length_m, width_m, cfg["shape"]["line_height_players"]),
        pitch_control(positions, length_m, width_m, cfg["pitch_control"]["cell_m"]),
    ]
    for s in stats:
        out = out.merge(s, on=KEY, how="left", validate="one_to_one")

    path = d / "frame_stats.parquet"
    out.to_parquet(path, index=False)
    print(f"wrote {path.relative_to(ROOT)}: {len(out):,} rows, "
          f"{path.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=load_config()["matches"]["demo"])
    frame_stats(ap.parse_args().match)


if __name__ == "__main__":
    main()
