"""Flat-ground pinhole camera (image pixel <-> ground point), curvature of a polyline, telemetry units.

Frame: origin = the ground point under the camera, x to the right, z forward (metres).
Camera at height h, pitched down by theta, focal length f (px), principal point (cx, cy) in pixel units
where pixel (u, v) covers [u, u+1) (centre u + 0.5). For a ground point:

    zc = h sin(theta) + z cos(theta)                   depth along the optical axis
    u  = cx + f x / zc
    v  = cy - f (z sin(theta) - h cos(theta)) / zc

Horizon row v_h = cy - f tan(theta); a ground row v maps back with zc = f h / (cos(theta) (v - v_h)).
On a straight road of width W the mask width in pixels is linear in v:  w(v) = W cos(theta) (v - v_h) / h,
which is how calibrate.py measures h and theta from the sim's own mask.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class CameraModel:
    width: int
    height_px: int
    f: float          # focal length, px
    cx: float
    cy: float
    cam_height: float  # m above the ground
    pitch: float      # rad, positive = looking down

    @classmethod
    def from_fov(cls, width: int, height_px: int, vfov_deg: float, cam_height: float, pitch: float) -> "CameraModel":
        f = (height_px / 2) / math.tan(math.radians(vfov_deg) / 2)     # Unity fieldOfView is vertical
        return cls(width, height_px, f, width / 2, height_px / 2, cam_height, pitch)

    @property
    def v_horizon(self) -> float:
        return self.cy - self.f * math.tan(self.pitch)

    def ground_to_image(self, x, z):
        s, c = math.sin(self.pitch), math.cos(self.pitch)
        zc = self.cam_height * s + np.asarray(z) * c
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.cx + self.f * np.asarray(x) / zc
            v = self.cy - self.f * (np.asarray(z) * s - self.cam_height * c) / zc
        return u, v, zc > 1e-3

    def image_to_ground(self, u, v):
        """Pixel coordinates (continuous, e.g. u + 0.5 for a pixel centre) -> (x, z); nan above the horizon."""
        dv = np.asarray(v, dtype=np.float64) - self.v_horizon
        with np.errstate(divide="ignore", invalid="ignore"):
            zc = np.where(dv > 1e-6, self.f * self.cam_height / (math.cos(self.pitch) * dv), np.nan)
        z = (zc - self.cam_height * math.sin(self.pitch)) / math.cos(self.pitch)
        x = (np.asarray(u, dtype=np.float64) - self.cx) * zc / self.f
        return x, z

    def to_dict(self) -> dict:
        return asdict(self)


def menger_curvature(p: np.ndarray, k: int = 2) -> np.ndarray:
    """|curvature| from triangles (i-k, i, i+k); ends copied from the nearest interior value."""
    n = len(p)
    out = np.zeros(n)
    if n < 2 * k + 1:
        return out
    a, b, c = p[:-2 * k], p[k:-k], p[2 * k:]
    ab, bc, ca = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    out[k:-k] = 2 * np.abs(cross) / np.maximum(ab * bc * ca, 1e-9)
    out[:k], out[-k:] = out[k], out[-k - 1]
    return out


# The sim divides speed, accel, position and velocity by 8 before sending them (sdsandbox
# TcpCarHandler.SendTelemetry: `car.GetVelocity() / 8.0f`, `tm.position / 8.0f`). Road widths, track_info,
# cte and everything measured from the image are in world units. The driver works in world metres throughout,
# so telemetry is converted once, at the boundary.
TELEM_SCALE = 8.0
SCALED_KEYS = ("speed", "pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z", "accel_x", "accel_y", "accel_z")


def to_world(msg: dict) -> dict:
    """Telemetry message with speed / pos / vel / accel in world metres (other fields untouched)."""
    out = dict(msg)
    for k in SCALED_KEYS:
        if k in out:
            out[k] = float(out[k]) * TELEM_SCALE
    return out


def load_calib(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found: run  python -m donkey_seg_drive.calibrate  first")
    return json.loads(p.read_text(encoding="utf-8"))
