"""Load config.yaml and resolve data paths."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Return the parsed config.yaml as a dict."""
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def half_name(half: int) -> str:
    """Map half number (1 or 2) to its file suffix ('1st' or '2nd')."""
    return load_config()["halves"][half]


def raw_path(kind: str, match: int, half: int | None = None) -> Path:
    """Path to a raw file. kind is one of: videos, gsr, bas, ball."""
    template = load_config()["paths"][kind]
    name = half_name(half) if half is not None else ""
    return ROOT / template.format(match=match, half_name=name)


def video_start_offset_s(match: int, half: int) -> float:
    """Seconds to add when seeking this half's MP4 by timestamp (0.0 or 1.0)."""
    v = load_config()["video"]
    return v["start_offset_s"] if [match, half] in v["offset_halves"] else 0.0
