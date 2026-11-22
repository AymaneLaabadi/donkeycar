"""Path and speed inside the visible corridor.

Path: points P_i = base_i + a_i * normal_i with a_i in [lo_i + m_i, hi_i - m_i] (m_i = safety margin).
Minimise the summed squared second differences of [behind-car, car, P_0 .. P_N] (a curvature proxy, the
classic "minimum-curvature racing line") -> a bound-constrained QP, solved by accelerated projected
gradient (FISTA) in ~1 ms. The two fixed leading points pin the car's position and heading. Result: the
path cuts corners toward the apex as far as the margin allows, recomputed every frame (receding horizon).

Speed: v_curve = min(sqrt(a_lat / |kappa|), the speed at which the understeering car can still reach
kappa with steer_reserve of full lock), then a backward pass with braking a_brake from the end of the
corridor, where the car must be slow enough for an unseen corner of radius blind_radius:
    v_end = sqrt(a_lat * blind_radius),   v_i = min(v_curve_i, sqrt(v_{i+1}^2 + 2 a_brake ds)).
So speed is limited by grip in seen corners AND by how much road is visible (never out-drive the view).
`aggression` (0..1] scales the calibrated grip and braking limits: the speed/safety knob.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .perception import Corridor


@dataclass
class Plan:
    path: np.ndarray          # (M, 2) from the car (0, 0) forward
    s: np.ndarray             # arc length
    kappa: np.ndarray         # unsigned curvature
    v: np.ndarray             # speed profile
    v_target: float
    ok: bool                  # corridor long enough for full speed
    note: str = ""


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


class Planner:
    def __init__(self, cfg: dict, dyn: dict, steer: dict | None = None):
        self.cfg = cfg
        self.dyn = dyn
        steer = steer or {}
        self.k_reach = cfg["steer_reserve"] * abs(steer.get("k_steer", 1e9))   # usable curvature at low speed
        self.k_us = steer.get("k_us", 0.0)
        self.prev_a: np.ndarray | None = None
        self.set_aggression(cfg["aggression"])

    def set_aggression(self, x: float) -> None:
        self.aggression = float(np.clip(x, 0.05, 1.0))
        c, d = self.cfg, self.dyn
        self.a_lat = self.aggression * d["a_lat_max"]
        self.a_brake = self.aggression * d["a_brake_max"]
        v_cap = c["v_max"] if c["v_max"] > 0 else d["v_top"]
        self.v_max = min(v_cap, d["v_top"])

    def margins(self, n: int, step: float, v: float) -> np.ndarray:
        c = self.cfg
        s = (np.arange(n) + 1) * step
        return c["car_half_width"] + c["margin"] + c["margin_per_speed"] * v + c["margin_per_m"] * s

    def solve_path(self, cor: Corridor, v: float) -> np.ndarray:
        n, step = cor.n, cor.step
        m = self.margins(n, step, v)
        lo, hi = cor.lo + m, cor.hi - m
        bad = lo > hi
        mid = 0.5 * (cor.lo + cor.hi)
        lo, hi = np.where(bad, mid, lo), np.where(bad, mid, hi)
        a = np.clip(mid if self.prev_a is None or len(self.prev_a) < 1 else
                    np.interp(np.arange(n), np.arange(len(self.prev_a)), self.prev_a), lo, hi)
        fixed = np.array([[0.0, -step], [0.0, 0.0]])
        lam = 1e-3                                            # tiny pull to the centre: unique on straights
        L = 32.0 + 2 * lam
        y, a_prev, tk = a.copy(), a.copy(), 1.0
        for _ in range(int(self.cfg["qp_iters"])):
            pts = np.vstack([fixed, cor.base + y[:, None] * cor.normal])
            d2 = pts[2:] - 2 * pts[1:-1] + pts[:-2]
            g = np.zeros_like(pts)
            g[:-2] += 2 * d2
            g[1:-1] -= 4 * d2
            g[2:] += 2 * d2
            grad = np.sum(g[2:] * cor.normal, axis=1) + 2 * lam * (y - mid)
            a_new = np.clip(y - grad / L, lo, hi)
            t_new = 0.5 * (1 + math.sqrt(1 + 4 * tk * tk))
            y = a_new + ((tk - 1) / t_new) * (a_new - a_prev)
            a_prev, tk = a_new, t_new
        self.prev_a = a_prev
        return np.vstack([[0.0, 0.0], cor.base + a_prev[:, None] * cor.normal])

    def plan(self, cor: Corridor, v_now: float) -> Plan:
        c = self.cfg
        if cor.n < 3:
            self.prev_a = None
            return Plan(np.zeros((1, 2)), np.zeros(1), np.zeros(1), np.zeros(1), 0.0, False, cor.note or "no corridor")
        path = self.solve_path(cor, v_now)
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        kap = menger_curvature(path, k=max(2, int(round(c["curvature_window"] / 2 / cor.step))))
        kap = np.convolve(np.pad(kap, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        v_lim = np.minimum(np.sqrt(self.a_lat / np.maximum(kap, 1e-4)), self.v_max)
        if self.k_us > 0:          # understeer: the reachable curvature k_reach / (1 + K_us v^2) must cover kappa
            v_reach = np.sqrt(np.maximum(self.k_reach / np.maximum(kap, 1e-4) - 1, 0) / self.k_us)
            v_lim = np.minimum(v_lim, np.maximum(v_reach, self.cfg["v_crawl"]))
        v = v_lim.copy()
        v[-1] = min(v[-1], math.sqrt(self.a_lat * c["blind_radius"]))
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * self.a_brake * seg[i]))
        horizon = max(v_now * c["react_s"], 0.3)
        v_target = float(v[s <= horizon].min()) if (s <= horizon).any() else float(v[0])
        ok = cor.length >= c["min_corridor"]
        if not ok:
            v_target = min(v_target, c["v_crawl"])
        return Plan(path, s, kap, v, v_target, ok, "" if ok else f"short corridor {cor.length:.1f} m")
