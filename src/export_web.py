"""Build the web player's clips and data: one segment per goal of the demo match.

For goal N (numbered from 1 in match order) writes <web.out>/goal_N.mp4 (zoomed footage) and
goal_N.js (one row per video frame, so overlays can follow the footage exactly), then goals.js,
the list behind the player's goal menu. They are scripts, not JSON, so the player also works
when web/index.html is opened straight from disk.

    python -m src.export_web --match 128057            # every goal
    python -m src.export_web --match 128057 --goal 3   # one goal
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import calibration, camera
from src.config import ROOT, load_config, raw_path
from src.match_stats import classify, running_totals
from src.player_stats import pass_lines

SIZE = (1920, 1080)
CARD = ["distance", "top_speed", "passes", "accuracy", "shots", "xt_added", "tackles", "blocks", "presses"]
HEAT_CELLS = (21, 14)   # about 5 m squares


def r(a, digits: int = 1) -> list:
    """Rounded plain list for JSON."""
    return np.round(np.asarray(a, float), digits).tolist()


def momentum_curve(stats: pd.DataFrame, half: int, frame: int, scale: float, fps: int) -> list[float]:
    """Team A minus team B (-1..1), one value per second from kickoff to this frame.

    Each value is one second old: the player draws towards the next value, which must not
    show what has not happened yet. stats has one row per frame, by half and frame.
    """
    lead = (stats["momentum_a"] - stats["momentum_b"]).to_numpy()
    now = int((stats["half"] < half).sum()) + frame   # frames since kickoff
    seconds = np.arange(now // fps + 2)
    return r((lead[((seconds - 1) * fps - 1).clip(0)] / scale).clip(-1, 1), 3)


def write_clip(video: cv2.VideoCapture, frames: np.ndarray, crops: np.ndarray,
               opacity: np.ndarray, fps: int, path: Path) -> None:
    """Encode the zoomed footage, one output frame per label frame."""
    cmd = (f"ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgr24 -s {SIZE[0]}x{SIZE[1]} -r {fps} -i - "
           "-c:v libx264 -crf 25 -preset fast -g 12 -pix_fmt yuv420p -movflags +faststart").split()
    ff = subprocess.Popen([*cmd, str(path)], stdin=subprocess.PIPE)
    video.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]) - 1)   # label frame k = video frame k, 1-based
    for f, crop in zip(frames, crops):
        ok, im = video.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {f}")
        ff.stdin.write(camera.render(im, opacity, crop, SIZE).tobytes())
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg failed")


def player_rows(pos: pd.DataFrame, cal: calibration.Calibration, crops: np.ndarray,
                start: int, roster: list[int]) -> list[list]:
    """Per frame, one row per player: is_a, is_keeper, x_m, y_m, then ring centre (px) and
    pixels per metre along x and y, in the 1920 x 1080 clip, then the player's place in roster."""
    xy = pos[["x_m", "y_m"]].to_numpy(float)
    i = pos["frame"].to_numpy() - start
    zoom = (SIZE[0] / crops[i, 2])[:, None]
    uv = (cal.feet(xy) - crops[i, :2]) * zoom
    rows = np.c_[pos["team"].eq("A"), pos["role"].eq("goalkeeper"), xy.round(2),
                 uv.round(1), (cal.axes(xy) * zoom).round(1), pos["player_id"].map(roster.index)]
    return [g.tolist() for g in np.split(rows, np.flatnonzero(np.diff(i)) + 1)]


def player_cards(stats: pd.DataFrame, passes: pd.DataFrame, pos: pd.DataFrame, roster: list[int],
                 half: int, frames: np.ndarray, fps: int) -> list[dict]:
    """Per player in roster: stats, one row of CARD values per second of the clip; heat, frames spent
    in each cell before the clip (row by row); passes, [clip frame it shows from, x, y, x2, y2,
    completed]. Positions are turned so the player's team attacks +x."""
    def until(t: pd.DataFrame, when: str, last: int) -> pd.Series:
        return (t["half"] < half) | ((t["half"] == half) & (t[when] <= last))

    seconds, cards = frames[::fps], []
    nx, ny = HEAT_CELLS
    for player in roster:
        s = stats[(stats["player_id"] == player) & until(stats, "frame", frames[-1])]
        s = s.assign(accuracy=100 * s["passes_completed_est"] / s["passes_judged"].replace(0, np.nan))
        # The latest row up to each second; none before a substitute comes on
        clock = np.where(s["half"] < half, 0, s["frame"])
        at = np.searchsorted(clock, seconds, "right") - 1
        rows = [[None if pd.isna(v) else round(float(v), 2) for v in s[CARD].iloc[i]] if i >= 0 else None for i in at]
        p = pos[(pos["player_id"] == player) & until(pos, "frame", frames[0] - 1)]
        flip = np.where(p["team_side"] == "left", 1, -1)
        i = ((p["x_m"] * flip / 105 + .5) * nx).astype(int).clip(0, nx - 1)
        j = ((p["y_m"] * flip / 68 + .5) * ny).astype(int).clip(0, ny - 1)
        own = passes[(passes["player_id"] == player) & until(passes, "known", frames[-1])]
        shown = np.where(own["half"] < half, 0, (own["known"] - frames[0]).clip(lower=0)).astype(int)
        lines = own[["x", "y", "x2", "y2"]].to_numpy(float).round(1).tolist()
        cards.append({"id": player, "stats": rows, "heat": np.bincount(j * nx + i, minlength=nx * ny).tolist(),
                      "passes": [[int(f), *line, int(c)] for f, line, c in zip(shown, lines, own["completed"])]})
    return cards


def find_goals(events: pd.DataFrame) -> list[dict]:
    """Goals in match order: n (from 1), half, frame, team, and the score [A, B] after each."""
    goals, score = [], {"A": 0, "B": 0}
    rows = events[events["label"] == "GOAL"].sort_values(["half", "frame"])
    for n, e in enumerate(rows.itertuples(), 1):
        score[e.team] += 1
        goals.append({"n": n, "half": int(e.half), "frame": int(e.frame), "team": str(e.team),
                      "score": [score["A"], score["B"]]})
    return goals


def write_menu(goals: list[dict], default: int, fps: int, out: Path) -> None:
    """Write goals.js, listing only the goals that have both a clip and data."""
    ready = [g for g in goals if all((out / f"goal_{g['n']}.{x}").exists() for x in ("js", "mp4"))]
    menu = {"fps": fps, "default": default, "goals": ready}
    (out / "goals.js").write_text(f"const MENU={json.dumps(menu)};", encoding="utf-8")
    print(f"menu: goals {[g['n'] for g in ready]} of {len(goals)}")


def export(match: int, goal: dict, clip: bool = True) -> None:
    """Write goal_N.js and (unless clip is False) goal_N.mp4 for one goal from find_goals."""
    cfg = load_config()
    web, fps = cfg["web"], cfg["video"]["fps"]
    half, half_name = goal["half"], cfg["halves"][goal["half"]]
    frames = np.arange(goal["frame"] - web["before_goal_s"] * fps,
                       goal["frame"] + web["after_goal_s"] * fps + 1)
    d = ROOT / cfg["paths"]["outputs"] / str(match)
    out = ROOT / web["out"]
    out.mkdir(parents=True, exist_ok=True)
    pos, ball, events, stats, totals_by_player = (pd.read_parquet(d / f"{n}.parquet") for n in (
        "positions", "ball", "events", "frame_stats", "player_stats"))
    t0 = time.time()

    # Camera path, with a margin so the smoothing has no edge effect
    cal = calibration.fit(ROOT / "calibration" / f"{match}_{half_name}.yaml")
    margin = 4 * web["smooth_frames"]
    wide = np.arange(frames[0] - margin, frames[-1] + margin + 1)
    pos_h = pos[(pos["half"] == half) & pos["frame"].between(wide[0], wide[-1])].sort_values(
        ["frame", "player_id"])
    ball_h = ball[ball["half"] == half].set_index("frame")[["x_m", "y_m"]]
    limits = [cfg["pitch"]["length_m"] / 2, cfg["pitch"]["width_m"] / 2]
    ball_u = cal.feet(ball_h.loc[wide].to_numpy(float).clip(-np.array(limits), limits))[:, 0]
    by_frame = {f: cal.feet(g[["x_m", "y_m"]].to_numpy(float)) for f, g in pos_h.groupby("frame")}
    video = cv2.VideoCapture(str(raw_path("videos", match, half)))
    mask = camera.picture_mask(video, [1000, 20000, int(frames[0]), 60000])
    crops = camera.camera_path(ball_u, [by_frame[f] for f in wide], mask,
                               tuple(web["crop_width_px"]), web["smooth_frames"])[margin:-margin]
    clip_path, crops_path = out / f"goal_{goal['n']}.mp4", out / f"goal_{goal['n']}_crops.npy"
    if not clip and clip_path.exists():   # the rings must fit the crops this clip was cut with
        saved = np.load(crops_path) if crops_path.exists() else np.empty((0, 4))
        if not np.array_equal(saved[:, 0], frames):
            raise SystemExit(f"{clip_path.name} was cut with other settings: run again without --data-only")
        crops = saved[:, 1:]
    dark = [(~mask[int(t):int(t + w * 9 / 16), int(x):int(x + w)]).mean() for x, t, w in crops]
    print(f"camera: zoom {SIZE[0] / crops[:, 2].max():.2f}-{SIZE[0] / crops[:, 2].min():.2f}x, "
          f"black area mean {100 * np.mean(dark):.1f} %, max {100 * np.max(dark):.1f} %")

    # Panels
    s = stats.sort_values(["half", "frame"])
    momentum = momentum_curve(s, half, int(frames[-1]), web["momentum_scale"], fps)
    held = s["possession"].astype(object)
    share = 100 * (held == "A").cumsum() / held.notna().cumsum().clip(lower=1)
    s = s.assign(share=share, held=held.where(held.notna(), "")).query("half == @half").set_index("frame")
    shape = s.filter(regex="^(width|line_height)_").rolling(fps, min_periods=1).mean().loc[frames]
    history = web["control_window_s"] * fps
    control = 100 * s["control_a"].rolling(web["control_smooth_frames"], min_periods=1).mean()
    classified = classify(events, ball, pos, cfg["ball"]["status"]["dead"], fps)
    totals = running_totals(classified, half, frames)
    ev = classified[classified["half"] == half]
    last = np.searchsorted(ev["frame"].to_numpy(), frames, "right") - 1
    now = pos_h[pos_h["frame"].between(frames[0], frames[-1])]
    minutes = ball.groupby("half")["frame"].max() / fps / 60
    before_min = float(minutes[minutes.index < half].sum())
    trail = web["ball_trail_frames"]
    roster = sorted(now["player_id"].unique().tolist())

    data = {
        "fps": fps, "half": half, "start": int(frames[0]), "n": len(frames),
        "players": player_rows(now, cal, crops, int(frames[0]), roster),
        "cards": player_cards(totals_by_player, pass_lines(classified, ball), pos, roster, half, frames, fps),
        "heatCells": HEAT_CELLS,
        "trail": trail,
        "ball": r(ball_h.loc[frames[0] - trail:frames[-1]], 2),
        "possession": r(s["share"].loc[frames]), "held": s["held"].loc[frames].tolist(),
        "controlWindow": history, "control": r(control.loc[frames[0] - history:frames[-1]], 2),
        "width": {t: r(shape[f"width_{t.lower()}"]) for t in "AB"},
        "line": {t: r(shape[f"line_height_{t.lower()}"]) for t in "AB"},
        "leftTeam": str(now.loc[now["team_side"] == "left", "team"].iloc[0]),
        "stats": {t: {k: r(v) for k, v in totals[t].items()} for t in "AB"},
        "events": [[ev["label"].iloc[i], ev["team"].iloc[i]] for i in last],
        "halfTimeMin": round(before_min, 3),
        "momentumIsSample": False, "momentumPerMin": 60,
        "momentum": momentum,
        "xt": {t: r(s[f"momentum_{t.lower()}"].loc[frames], 2) for t in "AB"},
    }
    for k, n in (("players", 0), ("ball", trail), ("possession", 0), ("held", 0),
                 ("control", history), ("events", 0)):
        if len(data[k]) != len(frames) + n:
            raise ValueError(f"{k}: {len(data[k])} rows for {len(frames)} frames")
    if clip:   # encoded under another name, so a stopped run leaves the old clip and data as they were
        part = clip_path.with_suffix(".part.mp4")
        write_clip(video, frames, crops, camera.fade(mask, web["fade_px"]), fps, part)
        part.replace(clip_path)
        np.save(crops_path, np.c_[frames, crops])
        print(f"wrote {clip_path.relative_to(ROOT)}: {len(frames) / fps:.0f} s, "
              f"{clip_path.stat().st_size / 1e6:.0f} MB")
    path = out / f"goal_{goal['n']}.js"
    path.write_text(f"setData({goal['n']}," + json.dumps(data, separators=(",", ":"), allow_nan=False)
                    + ");", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}: {path.stat().st_size / 1e6:.1f} MB")
    print(f"{time.time() - t0:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=load_config()["matches"]["demo"])
    ap.add_argument("--goal", type=int, help="goal number from 1 (default: every goal)")
    ap.add_argument("--data-only", action="store_true", help="skip the video")
    a = ap.parse_args()
    cfg = load_config()
    events = pd.read_parquet(ROOT / cfg["paths"]["outputs"] / str(a.match) / "events.parquet")
    goals = find_goals(events)
    if a.goal and a.goal not in [g["n"] for g in goals]:
        ap.error(f"--goal must be 1 to {len(goals)}")
    for g in goals:
        if a.goal in (None, g["n"]):
            print(f"-- goal {g['n']}: team {g['team']}, half {g['half']}, frame {g['frame']}")
            export(a.match, g, clip=not a.data_only)
    write_menu(goals, cfg["web"]["default_goal"], cfg["video"]["fps"], ROOT / cfg["web"]["out"])


if __name__ == "__main__":
    main()
