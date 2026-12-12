"""Virtual camera: a smooth 16:9 crop of the panorama that follows the ball.

The panorama is a curved, stitched picture with black corners. The crop is chosen to show
little of that black, and what is left fades into navy.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, median_filter

NAVY_BGR = np.array([22, 12, 7], "f4")
STEP = 10              # frames between crop searches; smoothed in between
HEAD_PX = 50           # room kept above a player's feet
MAX_BALL_OFFSET = .32  # ball's distance from the crop centre, as a fraction of crop width


def picture_mask(video: cv2.VideoCapture, frames: list[int]) -> np.ndarray:
    """True where the panorama holds picture rather than black filler."""
    brightest = 0
    for f in frames:
        video.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
        ok, im = video.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {f}")
        brightest = np.maximum(brightest, im.max(2))
    lit = brightest > 24
    h = len(lit)
    top = median_filter(lit.argmax(0), 41)
    bottom = median_filter(h - lit[::-1].argmax(0), 41)
    y = np.arange(h)[:, None]
    return (y >= top + 2) & (y < bottom - 2)


def fade(mask: np.ndarray, width_px: int) -> np.ndarray:
    """Opacity (h, w, 1) of the picture: 0 at the black edge, 1 from width_px inside it."""
    inside = distance_transform_edt(np.pad(mask, 1, constant_values=True))[1:-1, 1:-1]
    a = np.clip(inside / width_px, 0, 1)[..., None].astype("f4")
    return a * a * (3 - 2 * a)


def camera_path(ball_u: np.ndarray, players_uv: list[np.ndarray], mask: np.ndarray,
                width_range: tuple[int, int], smooth_frames: float) -> np.ndarray:
    """Crop per frame as (left, top, width) in panorama pixels; height is width * 9 / 16.

    Every STEP frames, tries crops on a grid and scores each on black area, zoom, distance of
    the ball from the centre and players left out. The result is smoothed over time.
    """
    ph, pw = mask.shape
    black = np.pad((~mask).astype("i8").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    at = np.arange(0, len(ball_u), STEP)
    picks = []
    for i in at:
        q, best = players_uv[i], None
        for w in range(width_range[0], width_range[1] + 1, 60):
            h = w * 9 // 16
            x = np.arange(0, pw - w + 1, 24)[:, None]
            y = np.arange(0, ph - h + 1, 15)[None]
            dark = (black[y + h, x + w] - black[y, x + w] - black[y + h, x] + black[y, x]) / (w * h)
            off = (ball_u[i] - x - w / 2) / w
            # the ball can be too close to the panorama's end to centre: only then allow more
            limit = max(MAX_BALL_OFFSET, np.abs(off).min())
            xx, yy = x[..., None], y[..., None]
            out = ((q[:, 0] < xx) | (q[:, 0] > xx + w)
                   | (q[:, 1] - HEAD_PX < yy) | (q[:, 1] > yy + h)).mean(-1)
            cost = (30 * dark + .3 * (width_range[1] - w) / 480 + 3 * off ** 2 + 1.5 * out
                    + 99 * (np.abs(off) > limit))
            j = np.unravel_index(cost.argmin(), cost.shape)
            if best is None or cost[j] < best[0]:
                best = (cost[j], w, x[j[0], 0] + w / 2, y[0, j[1]] + h / 2)
        picks.append(best[1:])
    w, cx, cy = (gaussian_filter1d(np.interp(np.arange(len(ball_u)), at, c), smooth_frames)
                 for c in np.array(picks, float).T)
    return np.c_[np.clip(cx - w / 2, 0, pw - w), np.clip(cy - w * 9 / 32, 0, ph - w * 9 / 16), w]


def render(im: np.ndarray, opacity: np.ndarray, crop: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """One output frame (BGR) of the given (width, height)."""
    left, top, w = crop
    a, b = int(left), min(im.shape[1], int(left + w) + 3)
    k = opacity[:, a:b]
    part = (im[:, a:b] * k + NAVY_BGR * (1 - k)).astype("u1")
    z = size[0] / w
    m = np.array([[z, 0, -(left - a) * z], [0, z, -top * z]])
    return cv2.warpAffine(part, m, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
