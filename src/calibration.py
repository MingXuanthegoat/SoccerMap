"""Map pitch metres to panorama pixels, so rings can be drawn under players.

The dataset's own pixel boxes are only approximate (up to ~45 px off), so this fits a camera
to painted line crossings marked by eye, in calibration/<match>_<half>.yaml. The panorama is
stitched from several cameras and no single camera matches it exactly: a small quadratic
correction, fitted on players' feet marked by eye, removes most of what is left.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# cx, cy, height (m), tilt, pan, roll (rad), horizontal and vertical scale, u0, v0 (px), cubic term
START = np.array([0, 55, 12, 0, 0, 0, 1600, 1600, 2048, 300, 0], float)
SCALE = [10, 10, 5, .1, .1, .1, 500, 500, 100, 100, 100]
RIDGE = 0.5   # keeps the correction small where few feet were marked


def project(q: np.ndarray, xy: np.ndarray, kind: str) -> np.ndarray:
    """Pitch points (n, 2) in metres -> pixels (n, 2) for a "cyl" or "sph" panorama camera."""
    cx, cy, h, tilt, pan, roll, f, g, u0, v0, k = q
    ray = np.c_[xy[:, 0] - cx, np.full(len(xy), h), cy - xy[:, 1]]   # right, down, forward
    d = Rotation.from_euler("yxz", [pan, tilt, roll]).apply(ray)
    r = np.hypot(d[:, 0], d[:, 2])
    t = np.arctan2(d[:, 0], d[:, 2])
    s = d[:, 1] / r if kind == "cyl" else np.arctan2(d[:, 1], r)
    return np.c_[u0 + f * t + k * t ** 3, v0 + g * s]


@dataclass
class Calibration:
    """Fitted camera plus feet correction for one half."""
    camera: np.ndarray
    kind: str
    weights: np.ndarray   # (6, 2) quadratic correction
    lo: np.ndarray        # pixel range covered by the marked feet
    hi: np.ndarray

    def _terms(self, uv: np.ndarray) -> np.ndarray:
        # Outside the marked range the correction is held constant: a quadratic would run away.
        uv = uv.clip(self.lo, self.hi)
        x, y = (uv[:, 0] - 2700) / 900, (uv[:, 1] - 350) / 200
        return np.c_[np.ones(len(uv)), x, y, x * x, x * y, y * y]

    def feet(self, xy: np.ndarray) -> np.ndarray:
        """Pixels (n, 2) where a player standing at xy (metres) touches the ground."""
        uv = project(self.camera, xy, self.kind)
        return uv + self._terms(uv) @ self.weights

    def axes(self, xy: np.ndarray) -> np.ndarray:
        """Pixels per metre at xy: (n, 4) as du/dx, dv/dx, du/dy, dv/dy."""
        def step(d: list[float]) -> np.ndarray:
            return project(self.camera, xy + d, self.kind) - project(self.camera, xy - d, self.kind)
        return np.c_[step(np.array([.5, 0])), step(np.array([0, .5]))]


def fit(path: Path) -> Calibration:
    """Fit the camera to the landmarks, then the correction to the marked feet."""
    marks = yaml.safe_load(path.read_text(encoding="utf-8"))
    land = np.array(marks["landmarks"], float)
    feet = np.array(marks["feet"], float)

    best = None
    for kind in ("cyl", "sph"):
        for tilt in (0, .3, -.3):
            q0 = START.copy()
            q0[3] = tilt
            r = least_squares(lambda q: (project(q, land[:, :2], kind) - land[:, 2:]).ravel(), q0,
                              x_scale=SCALE, loss="soft_l1", f_scale=5, max_nfev=3000)
            if best is None or r.cost < best[0]:
                best = (r.cost, kind, r.x)
    _, kind, camera = best

    cal = Calibration(camera, kind, np.zeros((6, 2)), feet[:, :2].min(0), feet[:, :2].max(0))
    terms = cal._terms(feet[:, :2])
    shift = feet[:, 2:] - feet[:, :2]
    cal.weights = np.linalg.solve(terms.T @ terms + RIDGE * np.eye(6), terms.T @ shift)

    e_land = np.hypot(*(project(camera, land[:, :2], kind) - land[:, 2:]).T)
    e_feet = np.hypot(*(shift - terms @ cal.weights).T)
    print(f"calibration ({kind}): lines median {np.median(e_land):.1f} px, max {e_land.max():.1f}; "
          f"feet median {np.median(e_feet):.1f} px, max {e_feet.max():.1f}")
    return cal
