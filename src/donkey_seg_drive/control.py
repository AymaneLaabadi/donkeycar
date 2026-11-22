"""Steering (pure pursuit with latency compensation) and speed (feedforward + PI, brake when too fast).

Latency: the command acts ~latency_s after the camera frame was taken. The path is therefore moved into
the pose the car will have by then (current speed, last commanded curvature) before pure pursuit:
without it the car reacts late and weaves at speed.

Pure pursuit: target = the path point ~L ahead (L grows with speed), curvature kappa = 2 x / d^2 (x =
lateral offset of the target, d its distance). A second, farther target (preview) starts the turn-in earlier.
Curvature -> steering inverts the calibrated understeer model kappa = k_steer s / (1 + K_us v^2) (the car
needs more lock the faster it goes), plus an integral on the measured curvature (yaw rate / speed).
Steering is rate limited, as a real servo is.
"""

from __future__ import annotations

import math

import numpy as np

from .planner import Plan


class Controller:
    def __init__(self, cfg: dict, calib: dict):
        self.cfg = cfg
        self.k_steer = calib["steer"]["k_steer"]               # 1/m per unit steering, + = right (low speed)
        self.k_us = calib["steer"].get("k_us", 0.0)            # understeer: kappa = k_steer s / (1 + k_us v^2)
        self.k_int = 0.0                                       # yaw-rate loop: integral of curvature error
        tab = np.array(calib["dynamics"]["throttle_table"])    # [[throttle, speed], ...] steady state
        order = np.argsort(tab[:, 1])
        self.ff_v, self.ff_t = tab[order, 1], tab[order, 0]
        self.steer = 0.0
        self.kappa_cmd = 0.0
        self.integ = 0.0
        self.target_pt = None

    def reset(self) -> None:
        self.steer = self.kappa_cmd = self.integ = self.k_int = 0.0

    def lookahead(self, v: float) -> float:
        l0, l1, lmax = self.cfg["lookahead"]
        return float(np.clip(l0 + l1 * v, l0, lmax))

    def steering(self, plan: Plan, v: float, dt: float, kappa_meas: float | None = None) -> float:
        c = self.cfg
        p = plan.path
        if len(p) < 2:
            self.target_pt = None
            return self.steer
        d = v * c["latency_s"]                                     # predicted pose after the latency
        phi = self.kappa_cmd * d
        px, pz = d * math.sin(phi / 2), d * math.cos(phi / 2)
        cs, sn = math.cos(phi), math.sin(phi)
        x = (p[:, 0] - px) * cs - (p[:, 1] - pz) * sn
        z = (p[:, 0] - px) * sn + (p[:, 1] - pz) * cs + c["axle_offset"]
        dist = np.hypot(x, z)

        def pursuit(L):
            L = min(L, float(dist.max()))
            idx = np.flatnonzero((dist >= L) & (z > 0))
            i = int(idx[0]) if len(idx) else len(p) - 1
            return 2.0 * x[i] / max(dist[i] ** 2, 1e-3), i

        L = self.lookahead(v)
        kappa, i = pursuit(L)
        # preview: a farther target that asks for a stronger turn the same way starts the turn-in earlier
        # (both agree on a steady arc, so nothing is counted twice)
        k2, i2 = pursuit(L + v * c["preview_s"])
        if k2 * kappa > 0 and abs(k2) > abs(kappa):
            kappa, i = kappa + c["preview_gain"] * (k2 - kappa), i2
        self.target_pt = (float(p[i, 0]), float(p[i, 1]))
        self.kappa_cmd = kappa
        return self._apply(kappa, v, dt, kappa_meas)

    def gain(self, v: float) -> float:
        """Curvature per unit steering at speed v (calibrated understeer model)."""
        return self.k_steer / (1.0 + self.k_us * v * v)

    def _apply(self, kappa: float, v: float, dt: float, kappa_meas: float | None) -> float:
        """Desired curvature -> steering: invert the understeer model, plus an integral on the measured
        curvature (yaw rate / speed from the IMU) for whatever the model misses."""
        c = self.cfg
        if kappa_meas is not None and v > 0.5:
            self.k_int = float(np.clip(self.k_int + c["k_int_gain"] * (kappa - kappa_meas) * dt, -0.3, 0.3))
        want = float(np.clip((kappa + self.k_int) / self.gain(v), -1.0, 1.0))
        rate = c["steer_rate"] * dt
        self.steer = float(np.clip(want, self.steer - rate, self.steer + rate))
        return self.steer

    def recovery_steering(self, road: np.ndarray, dt: float) -> float:
        """Fallback when no corridor can be traced: steer toward the road pixels in the lower image."""
        h, w = road.shape
        ys, xs = np.nonzero(road[int(h * 0.5):])
        want = self.steer if len(xs) < 20 else float(np.clip(1.5 * (xs.mean() - w / 2) / (w / 2), -1, 1))
        rate = self.cfg["steer_rate"] * dt
        self.steer = float(np.clip(want, self.steer - rate, self.steer + rate))
        self.kappa_cmd = self.steer * self.k_steer
        return self.steer

    def speed(self, v_target: float, v: float, dt: float) -> tuple[float, float]:
        """-> (throttle, brake)."""
        c = self.cfg
        err = v_target - v
        if err < -c["brake_deadband"]:
            self.integ = 0.0
            return 0.0, float(np.clip(-c["kb"] * err, 0.0, 1.0))
        ff = float(np.interp(v_target, self.ff_v, self.ff_t, left=0.0, right=1.0)) if v_target > 0.05 else 0.0
        self.integ = float(np.clip(self.integ + err * dt, -c["i_max"], c["i_max"]))
        thr = ff + c["kp"] * err + c["ki"] * self.integ
        return float(np.clip(thr, 0.0, 1.0)), 0.0
