"""Mask -> drivable corridor ahead of the car, robust to a noisy segmentation.

Each frame stands alone (no memory across frames: registering old views to the moving car added more error
than it removed; the Howe et al. 2022 racing stack works the same way). Post-processing, in order, each step
aimed at one failure mode of a segmentation model:
  1. threshold + morphological OPEN    removes isolated false-road specks (texture, reflections)
  2. morphological CLOSE               fills small false-background holes (missed centre lines, shadows)
  3. BEV projection, max_range         far rows cover metres per pixel; only trusted ground is used
  4. corridor tracing                  only road CONNECTED to the car is followed; cross-section gaps up to
                                       gap_bridge metres count as road; a side cut off by the field of view
                                       does not move the centre; the trace never turns tighter than
                                       min_turn_radius and stops where its centre leaves the seen area
  5. smooth centreline + edge fit      the corridor centreline, then each road edge, is fitted with a smooth curve along the corridor
                                       (robust: outlier sections are down-weighted) - the curve-fit idea of
                                       Howe et al., done along the traced corridor so it also works in
                                       hairpins. The fit may widen the measured corridor by at most
                                       fit_tolerance: it removes noise and false-road bulges, never adds road
  6. (planner) margins + confidence    distance-dependent safety margin; a short corridor = slow down
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import BevGrid


# ---------------------------------------------------------------------------- 1-2 image space
def _shift_reduce(b: np.ndarray, k: int, op, pad_value: bool) -> np.ndarray:
    """Separable square min/max filter (k odd) on a bool image."""
    r = k // 2
    if r == 0:
        return b
    p = np.pad(b, ((0, 0), (r, r)), constant_values=pad_value)
    out = p[:, 0:b.shape[1]].copy()
    for i in range(1, k):
        op(out, p[:, i:i + b.shape[1]], out=out)
    p = np.pad(out, ((r, r), (0, 0)), constant_values=pad_value)
    out2 = p[0:b.shape[0]].copy()
    for i in range(1, k):
        op(out2, p[i:i + b.shape[0]], out=out2)
    return out2


def dilate(b, k):
    return _shift_reduce(b, k, np.logical_or, False)


def erode(b, k):
    return _shift_reduce(b, k, np.logical_and, True)     # the border does not erode the road


def clean_mask(prob: np.ndarray, threshold: float, open_px: int, close_px: int) -> np.ndarray:
    """Road probability (or a {0,1} mask) -> cleaned bool road mask."""
    b = prob > threshold
    if open_px > 1:
        b = dilate(erode(b, open_px), open_px)
    if close_px > 1:
        b = erode(dilate(b, close_px), close_px)
    return b


def corrupt(mask: np.ndarray, rng: np.random.Generator, level: float) -> np.ndarray:
    """Synthetic segmentation errors for testing (level 0..1): speckle, false/missing blobs, ragged edges."""
    if level <= 0:
        return mask.astype(np.float32)
    h, w = mask.shape
    m = mask.astype(bool).copy()
    flip = rng.random((h, w)) < 0.04 * level                          # salt and pepper
    m ^= flip
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(rng.poisson(4 * level)):                            # blobs: half holes, half false road
        cy, cx = rng.uniform(h * 0.35, h), rng.uniform(0, w)
        ry, rx = rng.uniform(2, 10), rng.uniform(3, 18)
        blob = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
        m[blob] = rng.random() < 0.5
    edge = m ^ np.roll(m, 1, axis=1)                                   # ragged boundary
    m[edge & (rng.random((h, w)) < 0.5 * level)] ^= True
    return m.astype(np.float32)


# ---------------------------------------------------------------------------- 4-5 corridor
@dataclass
class Corridor:
    base: np.ndarray          # (N, 2) section origins (x, z), spacing = step
    normal: np.ndarray        # (N, 2) unit normals pointing to the car's right
    lo: np.ndarray            # (N,) road from base + lo*normal ...
    hi: np.ndarray            # ... to base + hi*normal (lo < 0 < hi usually)
    open_lo: np.ndarray       # (N,) bound cut by the field of view / unknown, not a seen road edge
    open_hi: np.ndarray
    step: float
    known_from: int = 0       # sections before this index were extrapolated back to the car
    note: str = ""
    trace: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.lo)

    @property
    def length(self) -> float:
        return self.n * self.step


def _bridge(road: np.ndarray, gap: int) -> np.ndarray:
    """Fill False runs of length <= gap that have road on both sides."""
    if gap <= 0 or not road.any():
        return road
    out = road.copy()
    idx = np.flatnonzero(road)
    holes = np.diff(idx) - 1
    for a, hlen in zip(idx[:-1], holes):
        if 0 < hlen <= gap:
            out[a + 1:a + 1 + hlen] = True
    return out


def _runs(b: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def robust_smooth(y: np.ndarray, lam: float, iters: int = 3) -> np.ndarray:
    """Whittaker smoother: argmin_z sum w (y - z)^2 + lam sum (second difference of z)^2, with Tukey
    reweighting so a few outlier sections (segmentation errors) barely move the curve. A spline-like fit:
    one small linear solve, no knots to place."""
    n = len(y)
    if n < 5 or lam <= 0:
        return y.copy()
    D = np.diff(np.eye(n), 2, axis=0)
    P = lam * D.T @ D
    w = np.ones(n)
    z = y.copy()
    for _ in range(iters):
        z = np.linalg.solve(np.diag(w) + P, w * y)
        r = np.abs(y - z)
        scale = 1.4826 * np.median(r) + 1e-3
        w = np.clip(1 - (r / (4.0 * scale)) ** 2, 0.0, 1.0) ** 2 + 1e-3
    return z


def trace_corridor(bev: np.ndarray, grid: BevGrid, cfg: dict) -> Corridor:
    thr, step, res = cfg["threshold"], cfg["trace_step"], grid.res
    max_half = cfg["max_half_width"]
    t = np.arange(-max_half, max_half + 1e-9, res)
    i0 = len(t) // 2
    gap = int(round(cfg["gap_bridge"] / res))
    max_turn = step / cfg["min_turn_radius"]
    pos, head = np.array([0.0, 0.0]), np.array([0.0, 1.0])
    rows, prev_c, unknown_steps, first_known = [], None, 0, None
    widths: list[float] = []                               # widths of sections with both edges seen
    max_steps = int(cfg["max_trace"] / step)
    for k in range(max_steps):
        nrm = np.array([head[1], -head[0]])
        vals = grid.lookup(bev, pos[0] + t * nrm[0], pos[1] + t * nrm[1])
        unk = np.isnan(vals)
        road = np.where(unk, False, vals > thr)
        if first_known is not None and unk[i0]:
            break                                          # the corridor leaves the seen area: stop here
        if not road.any():
            if first_known is None and unk[i0]:            # not yet in the seen area: go straight on
                unknown_steps += 1
                pos = pos + step * head
                rows.append(None)
                if unknown_steps * step > cfg["max_blind_start"]:
                    break
                continue
            break
        road = _bridge(road, gap)
        runs = _runs(road)
        jump = max_half if first_known is None else cfg["max_jump"] / res
        best = min(runs, key=lambda r: 0 if r[0] <= i0 <= r[1] else min(abs(r[0] - i0), abs(r[1] - i0)))
        if not (best[0] <= i0 <= best[1]) and min(abs(best[0] - i0), abs(best[1] - i0)) > jump:
            break
        a, b = best
        lo, hi = t[a] - res / 2, t[b] + res / 2
        open_lo = a == 0 or bool(unk[a - 1])
        open_hi = b == len(t) - 1 or bool(unk[b + 1])
        if first_known is None:
            first_known = len(rows)
        rows.append((pos.copy(), nrm, lo, hi, open_lo, open_hi))
        # A side cut by the unseen area is not a road edge: it must not pull the centre. Use the seen edge
        # and the width measured where both edges were seen; with both sides cut, keep going straight.
        if not open_lo and not open_hi:
            widths.append(hi - lo)
            off = 0.5 * (lo + hi)
        elif open_lo and open_hi:
            off = 0.0
        else:
            w = float(np.median(widths[-8:])) if widths else hi - lo
            off = hi - w / 2 if open_lo else lo + w / 2
        centre = pos + off * nrm
        if prev_c is not None:                              # follow the corridor, limited turn per step
            d = centre - prev_c
            if np.hypot(*d) > 1e-6:
                want = math.atan2(d[0], d[1])
                cur = math.atan2(head[0], head[1])
                dth = (want - cur + math.pi) % (2 * math.pi) - math.pi
                dth = max(-max_turn, min(max_turn, 0.7 * dth))
                head = np.array([math.sin(cur + dth), math.cos(cur + dth)])
        prev_c = centre
        pos = centre + step * head
        if np.hypot(*pos) > cfg["max_trace"] or abs(math.atan2(head[0], head[1])) > math.radians(150):
            break
    if first_known is None:
        return Corridor(*(np.zeros((0, 2)),) * 2, *(np.zeros(0),) * 2, *(np.zeros(0, bool),) * 2, step,
                        note="no road connected to the car")
    known = rows[first_known:]
    base = np.array([r[0] for r in known])
    nrm = np.array([r[1] for r in known])
    lo = np.array([r[2] for r in known])
    hi = np.array([r[3] for r in known])
    olo = np.array([r[4] for r in known])
    ohi = np.array([r[5] for r in known])
    # smooth centreline: the traced sections re-centre every step, so their centres jitter by a few cm, which
    # reads as sharp curvature. Fit the centreline (x and z along the corridor), take normals from the fitted
    # tangent, and express both measured edges relative to it.
    if len(base) >= 5:
        left, right = base + lo[:, None] * nrm, base + hi[:, None] * nrm
        mid = 0.5 * (left + right)
        base = np.stack([robust_smooth(mid[:, 0], cfg["centre_lambda"]),
                         robust_smooth(mid[:, 1], cfg["centre_lambda"])], axis=1)
        tan = np.gradient(base, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
        nrm = np.stack([tan[:, 1], -tan[:, 0]], axis=1)
        lo, hi = ((left - base) * nrm).sum(1), ((right - base) * nrm).sum(1)
    # smooth fit of both edges along the corridor; may widen the measurement by fit_tolerance at most
    tol = cfg["fit_tolerance"]
    lo = np.maximum(robust_smooth(lo, cfg["fit_lambda"]), lo - tol)
    hi = np.minimum(robust_smooth(hi, cfg["fit_lambda"]), hi + tol)
    # extrapolate the unseen stretch between the car and the first seen section
    if first_known:
        pre = np.arange(first_known)[:, None] * step * np.array([0.0, 1.0])   # the straight steps taken
        base = np.vstack([pre, base])
        nrm = np.vstack([np.tile(nrm[0], (first_known, 1)), nrm])
        lo, hi = np.concatenate([np.full(first_known, lo[0]), lo]), np.concatenate([np.full(first_known, hi[0]), hi])
        olo, ohi = np.concatenate([np.ones(first_known, bool), olo]), np.concatenate([np.ones(first_known, bool), ohi])
    return Corridor(base, nrm, lo, hi, olo, ohi, step, known_from=first_known)
