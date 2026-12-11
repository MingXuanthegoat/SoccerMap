"""Stream the first N frames of a GSR JSON and print its structure.

Never loads the whole file: annotations are streamed with ijson.

    python -m scripts.peek_gsr --match 128057 --half 1 --frames 300
"""
from __future__ import annotations

import argparse
import collections
import json
from decimal import Decimal

import ijson

from src.config import raw_path


def _plain(o):
    """Convert ijson Decimals to floats for printing."""
    if isinstance(o, Decimal):
        return float(o)
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_plain(v) for v in o]
    return o


def peek(match: int, half: int, n_frames: int) -> None:
    path = raw_path("gsr", match, half)
    print(f"file: {path} ({path.stat().st_size / 1e9:.2f} GB)")

    with open(path, "rb") as f:
        info = next(ijson.items(f, "info"))
    print("info:", json.dumps(_plain(info)))

    frames: dict[str, list[dict]] = collections.OrderedDict()
    with open(path, "rb") as f:
        for a in ijson.items(f, "annotations.item"):
            if a["image_id"] not in frames and len(frames) == n_frames:
                break
            frames.setdefault(a["image_id"], []).append(a)

    anns = [a for v in frames.values() for a in v]
    objs = [a for a in anns if a["supercategory"] == "object"]
    ids = list(frames)
    print(f"\nstreamed {len(ids)} frames: image_id {ids[0]} .. {ids[-1]} "
          f"(frame = int(image_id[-6:]) -> {int(ids[0][-6:])} .. {int(ids[-1][-6:])})")
    print("annotations per frame:", dict(collections.Counter(len(v) for v in frames.values())))
    print("supercategory x category_id:",
          dict(collections.Counter((a["supercategory"], a["category_id"]) for a in anns)))
    print("object keys:", sorted(objs[0].keys()))
    print("attributes keys:", sorted(objs[0]["attributes"].keys()))
    print("bbox_pitch keys:", sorted(objs[0]["bbox_pitch"].keys()))
    print("bbox_image keys:", sorted(objs[0]["bbox_image"].keys()))

    by_side = collections.defaultdict(set)
    for a in objs:
        by_side[a["attributes"]["team"]].add(a["attributes"]["player_id"])
    for side, pids in sorted(by_side.items()):
        print(f"team={side}: {len(pids)} player_ids {sorted(pids)}")

    first = ids[0]
    print(f"\nframe {int(first[-6:])}: player_id, role, team, x_m, y_m")
    for a in frames[first]:
        if a["supercategory"] != "object":
            continue
        at, p = a["attributes"], a["bbox_pitch"]
        print(f"  {at['player_id']:>7} {at['role']:<10} {at['team']:<5} "
              f"{float(p['x_bottom_middle']):7.2f} {float(p['y_bottom_middle']):7.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, default=128057)
    ap.add_argument("--half", type=int, choices=(1, 2), default=1)
    ap.add_argument("--frames", type=int, default=300)
    args = ap.parse_args()
    peek(args.match, args.half, args.frames)


if __name__ == "__main__":
    main()
