"""Flat-ground pinhole camera: image pixel <-> ground point, and the bird's-eye-view (BEV) grid.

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


class BevGrid:
    """Regular ground grid in the car frame; lut maps each cell to an image pixel (flat index) or -1."""

    def __init__(self, cam: CameraModel, res: float, x_half: float, z_range: tuple[float, float], max_range: float):
        self.cam, self.res = cam, res
        self.xs = np.arange(-x_half, x_half + 1e-9, res)
        self.zs = np.arange(z_range[0], z_range[1] + 1e-9, res)
        self.x0, self.z0 = self.xs[0], self.zs[0]
        self.nx, self.nz = len(self.xs), len(self.zs)
        X, Z = np.meshgrid(self.xs, self.zs)            # (nz, nx)
        self.X, self.Z = X, Z
        u, v, ok = cam.ground_to_image(X, Z)
        ui, vi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        ok &= (ui >= 0) & (ui < cam.width) & (vi >= 0) & (vi < cam.height_px) & (Z > 0) & (np.hypot(X, Z) <= max_range)
        ok &= vi > cam.v_horizon + 1                      # rows right at the horizon span tens of metres
        self.lut = np.where(ok, vi * cam.width + ui, -1)
        self.visible = ok

    def project(self, img: np.ndarray) -> np.ndarray:
        """HxW image (float) -> (nz, nx) BEV, nan where the camera does not see the ground."""
        flat = img.reshape(-1).astype(np.float32)
        out = np.full(self.lut.shape, np.nan, np.float32)
        out[self.visible] = flat[self.lut[self.visible]]
        return out

    def lookup(self, bev: np.ndarray, x, z) -> np.ndarray:
        """Nearest-cell values at points (nan outside the grid)."""
        ix = np.rint((np.asarray(x) - self.x0) / self.res).astype(np.int64)
        iz = np.rint((np.asarray(z) - self.z0) / self.res).astype(np.int64)
        ok = (ix >= 0) & (ix < self.nx) & (iz >= 0) & (iz < self.nz)
        out = np.full(np.shape(ix), np.nan, np.float32)
        out[ok] = bev[iz[ok], ix[ok]]
        return out

    def to_cell(self, x, z):
        return (np.asarray(x) - self.x0) / self.res, (np.asarray(z) - self.z0) / self.res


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
