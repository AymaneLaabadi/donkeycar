"""Low-level actuation from the calibrated car model: desired curvature -> steering, target speed -> throttle/brake.

Used by the teacher only (expert driver that generates labels); the learned driver predicts steering,
throttle and brake itself.

Curvature -> steering inverts the calibrated understeer model kappa = k_steer s / (1 + K_us v^2) (the car
needs more lock the faster it goes), plus an integral on the measured curvature (yaw rate / speed).
Steering is rate limited, as a real servo is. Speed: throttle feedforward from the steady-state table + PI,
brake when too fast.
"""

from __future__ import annotations

import numpy as np


class Controller:
    def __init__(self, cfg: dict, calib: dict):
        self.cfg = cfg
        self.k_steer = calib["steer"]["k_steer"]               # 1/m per unit steering, + = right (low speed)
        self.k_us = calib["steer"].get("k_us", 0.0)            # understeer: kappa = k_steer s / (1 + k_us v^2)
        tab = np.array(calib["dynamics"]["throttle_table"])    # [[throttle, speed], ...] steady state
        order = np.argsort(tab[:, 1])
        self.ff_v, self.ff_t = tab[order, 1], tab[order, 0]
        self.reset()

    def reset(self) -> None:
        self.steer = 0.0
        self.k_int = 0.0                                       # yaw-rate loop: integral of curvature error
        self.integ = 0.0                                       # speed PI integral

    def gain(self, v: float) -> float:
        """Curvature per unit steering at speed v (calibrated understeer model)."""
        return self.k_steer / (1.0 + self.k_us * v * v)

    def steering_for(self, kappa: float, v: float, dt: float, kappa_meas: float | None = None) -> float:
        """Desired curvature -> steering in [-1, 1]: invert the understeer model, plus an integral on the
        measured curvature (yaw rate / speed from the IMU) for whatever the model misses. Rate limited."""
        c = self.cfg
        if kappa_meas is not None and v > 0.5:
            self.k_int = float(np.clip(self.k_int + c["k_int_gain"] * (kappa - kappa_meas) * dt, -0.3, 0.3))
        want = float(np.clip((kappa + self.k_int) / self.gain(v), -1.0, 1.0))
        rate = c["steer_rate"] * dt
        self.steer = float(np.clip(want, self.steer - rate, self.steer + rate))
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
