"""Frame sync check: draw GSR boxes on a decoded video frame, next to the top-down pitch.

Pass if the boxes sit on the players and the pitch plot matches the picture.
Also reports whether OpenCV seeking (CAP_PROP_POS_FRAMES) lands on the same frame
as sequential decoding, which decides how render.py may read frames.

    python -m scripts.sync_check --match 128057 --half 1 --frame 1000
"""
from __future__ import annotations

import argparse
import time

import cv2
import ijson
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import ROOT, load_config, raw_path

TEAM_COLOURS = {"left": (230, 80, 60), "right": (60, 140, 230)}  # RGB


def read_frame_sequential(path: str, frame: int) -> np.ndarray:
    """Decode frames 1..frame in order and return frame `frame` (1-based) as RGB."""
    cap = cv2.VideoCapture(path)
    for _ in range(frame - 1):
        if not cap.grab():
            raise RuntimeError(f"video ended before frame {frame}")
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not read frame {frame}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_frame_seek(path: str, frame: int) -> np.ndarray:
    """Seek to frame `frame` (1-based) with CAP_PROP_POS_FRAMES and return it as RGB."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not seek to frame {frame}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def gsr_objects(match: int, half: int, frame: int) -> list[dict]:
    """Stream the GSR file until `frame` and return its object annotations."""
    target = f"{frame:06d}"
    out: list[dict] = []
    with open(raw_path("gsr", match, half), "rb") as f:
        for a in ijson.items(f, "annotations.item"):
            fid = a["image_id"][-6:]
            if fid == target and a["supercategory"] == "object":
                out.append(a)
            elif fid > target:
                break
    return out


def draw(match: int, half: int, frame: int) -> None:
    video = str(raw_path("videos", match, half))
    cap = cv2.VideoCapture(video)
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    print(f"video: {n_video} frames reported at {fps:.2f} fps")

    t0 = time.time()
    img = read_frame_sequential(video, frame)
    print(f"sequential decode to frame {frame}: {time.time() - t0:.1f} s, shape {img.shape}")
    t0 = time.time()
    img_seek = read_frame_seek(video, frame)
    diff = float(np.abs(img.astype(np.int16) - img_seek.astype(np.int16)).mean())
    print(f"seek decode: {time.time() - t0:.1f} s, mean |pixel diff| vs sequential = {diff:.2f}"
          f" -> {'seek is frame-accurate' if diff < 1.0 else 'SEEK IS NOT FRAME-ACCURATE'}")

    objs = gsr_objects(match, half, frame)
    print(f"GSR objects at frame {frame}: {len(objs)}")

    ball = np.load(raw_path("ball", match, half))
    row = int(np.flatnonzero(ball["frame"] == frame)[0])
    bx, by, bs = float(ball["x"][row]), float(ball["y"][row]), int(ball["status"][row])
    print(f"ball at frame {frame}: x={bx:.2f} y={by:.2f} status={bs}")

    canvas = img.copy()
    for a in objs:
        b, at = a["bbox_image"], a["attributes"]
        x, y, w, h = int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"])
        colour = TEAM_COLOURS[at["team"]]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, 3)
        cv2.putText(canvas, str(at["player_id"])[-3:], (x, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2, cv2.LINE_AA)

    cfg = load_config()["pitch"]
    hl, hw = cfg["length_m"] / 2, cfg["width_m"] / 2
    fig, (ax_v, ax_p) = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={"height_ratios": [1.1, 1]})
    ax_v.imshow(canvas)
    ax_v.set_title(f"{match} half {half}, video frame {frame} with GSR bbox_image (last 3 digits of player_id)")
    ax_v.axis("off")

    ax_p.add_patch(plt.Rectangle((-hl, -hw), 2 * hl, 2 * hw, fill=False, lw=1.5))
    ax_p.plot([0, 0], [-hw, hw], "k-", lw=1)
    ax_p.add_patch(plt.Circle((0, 0), 9.15, fill=False, lw=1))
    for a in objs:
        at, p = a["attributes"], a["bbox_pitch"]
        px, py = float(p["x_bottom_middle"]), float(p["y_bottom_middle"])
        c = np.array(TEAM_COLOURS[at["team"]]) / 255
        ax_p.scatter(px, py, s=160, color=c, marker="s" if at["role"] == "goalkeeper" else "o", zorder=3)
        ax_p.annotate(str(at["player_id"])[-3:], (px, py), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax_p.scatter(bx, by, s=80, color="black", zorder=4, label=f"ball (status {bs})")
    ax_p.set_xlim(-hl - 6, hl + 6)
    ax_p.set_ylim(hw + 4, -hw - 4)  # y towards the near touchline points down, as in the camera view
    ax_p.set_aspect("equal")
    ax_p.set_title("top-down pitch (x right, y towards camera touchline); red = left side, blue = right side")
    ax_p.legend(loc="upper right")

    out = ROOT / "outputs" / str(match) / f"sync_half{half}_frame{frame}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    print(f"saved {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=128057)
    ap.add_argument("--half", type=int, choices=(1, 2), default=1)
    ap.add_argument("--frame", type=int, default=1000)
    args = ap.parse_args()
    draw(args.match, args.half, args.frame)


if __name__ == "__main__":
    main()
