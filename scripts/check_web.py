"""Check the web player's export: recount the stats another way and draw the rings.

    python -m scripts.check_web              # every goal in the menu: recount, and
                                             # outputs/<match>/check_web_rings_<goal>.png
    python -m scripts.check_web --shots      # also a picture strip of every shot and goal
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.config import ROOT, load_config, raw_path
from src.match_stats import PASSES, classify


def recount(events: pd.DataFrame, half: int, frame: int) -> dict[str, dict[str, float]]:
    """Plain event-by-event loop, sharing no counting code with src.match_stats."""
    ev = [e for e in events.sort_values(["half", "frame"], kind="stable").itertuples()
          if (e.half, e.frame) <= (half, frame)]
    out = {t: dict(goals=0, shots=0, passes=0, done=0, judged=0) for t in "AB"}
    for i, e in enumerate(ev):
        o = out[e.team]
        o["goals"] += e.label == "GOAL"
        o["shots"] += e.label in ("SHOT", "GOAL")
        if e.label in PASSES:
            o["passes"] += 1
            if i + 1 < len(ev) and ev[i + 1].half == e.half:
                o["judged"] += 1
                o["done"] += ev[i + 1].team == e.team and ev[i + 1].label != "OUT"
    return out


def rings(data: dict, clip: str, n: int) -> np.ndarray:
    """Contact sheet of n evenly spaced frames with the exported rings drawn on."""
    video, tiles = cv2.VideoCapture(clip), []
    a = np.linspace(0, 2 * np.pi, 40)
    for f in np.linspace(0, data["n"] - 1, n).astype(int):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        im = video.read()[1]
        for p in data["players"][f]:
            u, v, ux, vx, uy, vy = p[4:10]
            pts = np.c_[u + .8 * (ux * np.cos(a) + uy * np.sin(a)), v + .8 * (vx * np.cos(a) + vy * np.sin(a))]
            cv2.polylines(im, [np.round(pts).astype(int)], True, (0, 255, 255) if p[0] else (255, 80, 255), 2)
        cv2.putText(im, f"{f}", (20, 60), 0, 2, (255, 255, 255), 4)
        tiles.append(im[:760])
    return np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, n, 2)])


def shot_strips(cl: pd.DataFrame, positions: pd.DataFrame, cfg: dict, match: int) -> None:
    """One PNG per half: four moments after each shot, around the goal being attacked."""
    d = ROOT / cfg["paths"]["outputs"] / str(match)
    for half in cfg["halves"]:
        video = cv2.VideoCapture(str(raw_path("videos", match, half)))
        rows = []
        for e in cl[(cl["half"] == half) & cl["label"].isin(["SHOT", "GOAL"])].itertuples():
            side = positions.loc[(positions["half"] == half) & (positions["team"] == e.team), "team_side"].iloc[0]
            x0 = 2650 if side == "left" else 600
            row = []
            for dt in (0, 12, 25, 45):
                video.set(cv2.CAP_PROP_POS_FRAMES, e.frame - 1 + dt)
                row.append(video.read()[1][150:500, x0:x0 + 900])
            row = np.hstack(row)
            cv2.putText(row, f"#{e.Index} {e.team} {e.label} on_target={e.on_target}", (10, 40), 0, 1.1, (0, 255, 255), 3)
            rows.append(row)
        for k in range(0, len(rows), 5):
            cv2.imwrite(str(d / f"check_web_shots_{half}_{k // 5}.png"), np.vstack(rows[k:k + 5])[::2, ::2])


def check_cards(data: dict, d: Path, half: int, start: int) -> None:
    """Every player card against player_stats and positions, at the clip's first, middle and last second."""
    stats, pos = (pd.read_parquet(d / f"{n}.parquet") for n in ("player_stats", "positions"))
    for second in (0, data["n"] // 50, (data["n"] - 1) // data["fps"]):
        frame = start + second * data["fps"]
        s = stats[(stats["half"] == half) & (stats["frame"] == frame)].set_index("player_id")
        assert len(s) == len(data["players"][second * data["fps"]])
        for row in data["players"][second * data["fps"]]:
            card = data["cards"][int(row[10])]
            got, w = card["stats"][second], s.loc[card["id"]]
            want = [w.distance, w.top_speed, w.passes, 100 * w.passes_completed_est / w.passes_judged if w.passes_judged else None,
                    w.shots, w.xt_added, w.tackles, w.blocks, w.presses]
            assert all(a is b or abs(a - b) < .006 for a, b in zip(got, want)), (card["id"], got, want)
            assert sum(p[0] <= second * data["fps"] for p in card["passes"]) == w.passes_judged, card["id"]
    earlier = pos[(pos["half"] < half) | ((pos["half"] == half) & (pos["frame"] < start))].groupby("player_id").size()
    for card in data["cards"]:
        assert sum(card["heat"]) == earlier.get(card["id"], 0), card["id"]
    print(f"{len(data['cards'])} player cards match player_stats; heatmaps hold every earlier frame")


def check_goal(goal: dict, web: Path, events: pd.DataFrame, fs: pd.DataFrame, out: Path) -> None:
    """Recount one goal's exported stats, check its clip's length and draw its rings."""
    text = (web / f"goal_{goal['n']}.js").read_text(encoding="utf-8")
    data = json.loads(text[len(f"setData({goal['n']},"):-2])
    clip = str(web / f"goal_{goal['n']}.mp4")
    half, start = data["half"], data["start"]
    for i in range(0, data["n"], 25):
        want = recount(events, half, start + i)
        for t in "AB":
            got, w = data["stats"][t], want[t]
            for k in ("goals", "shots", "passes"):
                assert got[k][i] == w[k], (i, t, k, got[k][i], w[k])
            assert abs(got["pass_accuracy"][i] - 100 * w["done"] / w["judged"]) < .06, (i, t)
    print("goals, shots, passes and pass accuracy match an independent recount")

    video = cv2.VideoCapture(clip)
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == data["n"], "clip and data differ in length"
    cut = np.load(web / f"goal_{goal['n']}_crops.npy")[:, 0]
    assert np.array_equal(cut, start + np.arange(data["n"])), "clip was cut from other frames than the data"
    now = fs[(fs["half"] == half) & fs["frame"].between(start, start + data["n"] - 1)]
    off = np.abs(now["control_a"].to_numpy() * 100 - data["control"][data["controlWindow"]:]).max()
    print(f"pitch control: smoothed values within {off:.1f} points of frame_stats")

    lead = (fs["momentum_a"] - fs["momentum_b"]).to_numpy() / load_config()["web"]["momentum_scale"]
    before = int((fs["half"] < half).sum())
    for i in range(0, data["n"], 25):   # drawn value: between the true ones 1 and 2 seconds ago
        at = (before + start + i) / data["fps"]
        a, b = data["momentum"][int(at):int(at) + 2]
        past = lead[before + start + i - 1 - 2 * data["fps"]:before + start + i]
        assert past.min() - 1e-3 <= a + (b - a) * (at % 1) <= past.max() + 1e-3, (i, a, b)
    for t in "AB":
        assert np.abs(now[f"momentum_{t.lower()}"].to_numpy() - data["xt"][t]).max() < .0051, t
    assert not data["momentumIsSample"]
    check_cards(data, out, half, start)
    print("momentum follows frame_stats and never runs ahead of it")
    cv2.imwrite(str(out / f"check_web_rings_{goal['n']}.png"), rings(data, clip, 12)[::2, ::2])


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=cfg["matches"]["demo"])
    ap.add_argument("--shots", action="store_true")
    a = ap.parse_args()
    d, web = ROOT / cfg["paths"]["outputs"] / str(a.match), ROOT / cfg["web"]["out"]
    menu = json.loads((web / "goals.js").read_text(encoding="utf-8")[len("const MENU="):-1])
    events, ball, pos, fs = (pd.read_parquet(d / f"{n}.parquet")
                             for n in ("events", "ball", "positions", "frame_stats"))

    for goal in menu["goals"]:
        print(f"-- goal {goal['n']}")
        check_goal(goal, web, events, fs, d)

    cl = classify(events, ball, pos, cfg["ball"]["status"]["dead"], cfg["video"]["fps"])
    shots = cl[cl["label"].isin(["SHOT", "GOAL"])]
    print(shots.groupby("team")["on_target"].agg(shots="size", on_target="sum").to_string())
    if a.shots:
        shot_strips(cl, pos, cfg, a.match)


if __name__ == "__main__":
    main()
