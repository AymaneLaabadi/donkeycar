"""Teacher raceline: minimum-curvature line over the whole closed track + a speed profile from the calibrated car.

    python -m donkey_seg_drive.raceline --seeds 700001 700003            # summary + plots (out/raceline/)
    python -m donkey_seg_drive.raceline --split train                    # every circuit of a plan.json
    python -m donkey_seg_drive.raceline --seeds 700001 --aggression 0.7  # slower / safer profile
    python -m donkey_seg_drive.raceline --seeds 700001 365 --check-sim   # offline nodes == sim nodes? (starts the sim)

Used only to generate labels (training time); the learned driver never sees it.

1. Line. Points P_i = c_i + a_i n_i (c = centreline node, n = unit normal), a_i in [-h, h] with
   h = width/2 - car half width - margin. Minimise sum_i |P_{i-1} - 2 P_i + P_{i+1}|^2 (closed loop): the
   classic minimum-curvature racing line (not lap-time optimal, but fast and smooth: it uses the whole width,
   apex on the inside). Small box-constrained QP, solved exactly with ADMM (dense, N ~ 40..250 nodes),
   re-solved with weights that correct for node spacing and push down the PEAK curvature (IRLS toward min-max,
   see min_curvature_offsets). Where the line is still tighter than full lock, the margin drops to 0 locally.
2. Resampling. Closed Catmull-Rom spline through P at `spacing` metres; signed curvature from circles through
   points +-2 m apart (the car's length; same scale as the centreline nodes), averaged over +-1 m. kappa > 0 = turning toward +n (see track.py).
3. Speed. v_lim = min(sqrt(a_lat / |kappa|), steering reach, v_max), where steering reach inverts the calibrated
   understeer model kappa = k_steer s / (1 + K_us v^2) with s = steer_reserve (beyond it: full lock).
   "infeasible" = tighter than full lock (k_steer, min radius ~5.9 m): the car cannot follow the line there. Then a forward pass (traction,
   a_acc fading to 0 at top speed) and a backward pass (braking), both inside the friction ellipse
   (a_long_avail = a_long sqrt(1 - (a_lat_used / a_lat)^2)), on the closed loop starting from its slowest point.
   `aggression` scales a_lat, a_acc and a_brake: the teacher's speed / safety knob.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import load_config
from .geometry import load_calib
from .track import Track


@dataclass
class Raceline:
    s: np.ndarray            # (M,) arc length from node 0, m (closed: s[-1] + ds_last = length)
    xy: np.ndarray           # (M, 2) points (same frame as the track nodes)
    heading: np.ndarray      # (M,) rad, atan2(dz, dx)
    kappa: np.ndarray        # (M,) signed curvature, 1/m (> 0 = toward +normal)
    v: np.ndarray            # (M,) target speed, m/s
    v_lim: np.ndarray        # (M,) cornering limit before the acceleration / braking passes
    offset: np.ndarray       # (M,) lateral offset from the centreline, m (+ = toward +normal)
    margin: np.ndarray       # (M,) edge margin the line was planned with, m (0 where relaxed, see compute_raceline)
    length: float
    lap_time: float          # s, flying lap of the profile (model estimate)
    infeasible: int          # samples whose curvature the car cannot steer at any speed
    params: dict

    def to_dict(self) -> dict:
        out = {k: getattr(self, k).round(5).tolist() for k in ("s", "xy", "heading", "kappa", "v", "v_lim", "offset", "margin")}
        out.update(length=self.length, lap_time=self.lap_time, infeasible=self.infeasible, params=self.params)
        return out


# ---------------------------------------------------------------------------- 1. line
def _second_diff(n: int) -> np.ndarray:
    D = np.zeros((n, n))
    i = np.arange(n)
    D[i, (i - 1) % n] = 1.0
    D[i, i] = -2.0
    D[i, (i + 1) % n] = 1.0
    return D


def _box_qp(Q: np.ndarray, q: np.ndarray, lo, hi, z0: np.ndarray,
            iters: int = 5000, tol: float = 1e-7) -> np.ndarray:
    """min a'Qa + 2q'a  s.t. lo <= a <= hi (ADMM, dense)."""
    n = len(q)
    rho = 2.0 * float(np.trace(Q)) / n
    K = np.linalg.inv(2.0 * Q + rho * np.eye(n))
    z, u = z0.copy(), np.zeros(n)
    for _ in range(iters):
        a = K @ (-2.0 * q + rho * (z - u))
        z_old = z
        z = np.clip(a + u, lo, hi)
        u += a - z
        if np.max(np.abs(a - z)) < tol and np.max(np.abs(z - z_old)) < tol:
            break
    return z


def min_curvature_offsets(track: Track, half_free, centre_weight: float = 1e-3, p_max: float = 8.0,
                          smooth_weight: float = 1.0, damping: float = 0.5) -> np.ndarray:
    """a (N,) in [-half_free, half_free] (scalar or per node) minimising the closed-loop curvature of c + a n.

    Iteratively reweighted least squares, each step an exact box-constrained QP:
    * spacing: curvature ~ |second difference| / ds^2. With a fixed node index, moving points to the inside of a
      corner shortens ds and the plain second difference under-counts the curvature there, so each row is weighted
      by (step / ds_i)^2 of the previous solution.
    * peaks: a squared objective accepts one sharp peak to save curvature elsewhere (hairpins came out tighter
      than the centreline), but the steering limit cares about the MAXIMUM. Rows are weighted by
      (|kappa_i| / max |kappa|)^(p - 2), with p ramped 2 -> p_max (IRLS for the L_p norm, p large ~ min-max),
      weights damped geometrically between steps. The plain (p = 2) term is kept with weight smooth_weight: the
      peak weights alone make the curvature wavy elsewhere (wobbly steering labels); with both, the peak is almost
      as low and the curvature varies less than the plain line's. The solution with the lowest peak is returned."""
    c, nrm = track.nodes, track.normals()
    n = len(c)
    half_free = np.broadcast_to(np.asarray(half_free, dtype=np.float64), (n,))
    if np.all(half_free <= 1e-6):
        return np.zeros(n)
    D0 = _second_diff(n)
    step = track.length() / n
    ramp = [2.0, 2.0] + list(np.arange(3.0, p_max + 1e-9, 1.0)) + [p_max] * 4 if p_max > 2 else [2.0, 2.0]
    a, w = np.zeros(n), np.ones(n)
    best, best_k = a, np.inf
    for it, pw in enumerate(ramp):
        P = c + a[:, None] * nrm
        ds = 0.5 * (np.linalg.norm(P - np.roll(P, 1, axis=0), axis=1) + np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1))
        if pw > 2:
            k = np.abs(signed_curvature_closed(P, 1, 1))
            wn = np.maximum(k / max(k.max(), 1e-9), 1e-3) ** (pw - 2)
            wn /= wn.mean()
            w = np.exp(damping * np.log(w) + (1 - damping) * np.log(wn))
        D = D0 * ((step / np.maximum(ds, 1e-3)) ** 2 * np.sqrt(smooth_weight + w))[:, None]
        Ax, Az = D * nrm[:, 0][None, :], D * nrm[:, 1][None, :]      # D diag(n_x), D diag(n_z)
        Q = Ax.T @ Ax + Az.T @ Az + centre_weight * np.eye(n)        # objective a'Qa + 2q'a
        q = Ax.T @ (D @ c[:, 0]) + Az.T @ (D @ c[:, 1])
        a = _box_qp(Q, q, -half_free, half_free, a)
        if it >= 1:                                                  # after the spacing weights are in
            xy, _ = catmull_rom_closed(c + a[:, None] * nrm, 0.5)
            k_max = float(np.abs(signed_curvature_closed(xy, 4, 2)).max())
            if k_max < best_k:
                best, best_k = a.copy(), k_max
    return best


# ---------------------------------------------------------------------------- 2. resampling
def catmull_rom_closed(p: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed uniform Catmull-Rom spline through p, resampled at ~spacing m. -> (points, param of each)."""
    n = len(p)
    seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    sub = np.maximum(1, np.ceil(seg / spacing).astype(int))
    out, par = [], []
    for i in range(n):
        p0, p1, p2, p3 = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
        t = np.arange(sub[i])[:, None] / sub[i]
        pts = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                     + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
        out.append(pts)
        par.append(i + t[:, 0])
    return np.vstack(out), np.concatenate(par)


def signed_curvature_closed(p: np.ndarray, k: int = 2, smooth: int = 2) -> np.ndarray:
    """Signed curvature from circles through (i-k, i, i+k) on a closed polyline, circular moving average."""
    a, b, c = np.roll(p, k, axis=0), p, np.roll(p, -k, axis=0)
    ab, bc, ca = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    kap = 2 * cross / np.maximum(ab * bc * ca, 1e-12)
    if smooth > 0:
        w = 2 * smooth + 1
        kap = np.convolve(np.concatenate([kap[-smooth:], kap, kap[:smooth]]), np.ones(w) / w, mode="valid")
    return kap


# ---------------------------------------------------------------------------- 3. speed
def speed_profile(kappa: np.ndarray, ds: np.ndarray, calib: dict, p: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """-> (v, v_lim, infeasible count). ds[i] = distance from sample i to i+1 (closed)."""
    d, st = calib["dynamics"], calib["steer"]
    g = float(p["aggression"])
    a_lat, a_brk, a_acc = g * d["a_lat_max"], g * d["a_brake_max"], g * d["a_acc_max"]
    v_top = d["v_top"]
    v_max = min(p["v_max"], v_top) if p["v_max"] > 0 else v_top
    k = np.maximum(np.abs(kappa), 1e-5)
    v_lim = np.minimum(np.sqrt(a_lat / k), v_max)
    k_reach = p["steer_reserve"] * abs(st["k_steer"])
    k_us = st.get("k_us", 0.0)
    k_lock = abs(st["k_steer"])
    infeasible = k > k_lock                         # tighter than full lock: the car cannot follow it at all
    if k_us > 0:                                    # understeer: kappa = k_steer s / (1 + K_us v^2) must reach k
        k_use = np.where(k <= k_reach, k_reach, k_lock)    # plan with the reserve; past it, full lock
        v_reach = np.sqrt(np.maximum(k_use / k - 1.0, 0.0) / k_us)
        v_lim = np.minimum(v_lim, np.where(k <= k_reach, v_reach, np.maximum(v_reach, p["v_crawl"])))
    v_lim = np.where(infeasible, p["v_crawl"], np.maximum(v_lim, p["v_crawl"]))

    def avail(v, kk, a_long):
        use = np.clip(v * v * kk / a_lat, 0.0, 1.0)
        return a_long * max(math.sqrt(1.0 - use * use), 0.05)

    n = len(v_lim)
    i0 = int(np.argmin(v_lim))                      # the slowest point is never limited by its neighbours
    order = (np.arange(n) + i0) % n
    vl, kk, dd = v_lim[order], k[order], ds[order]
    v = vl.copy()
    for _ in range(2):                              # forward (traction) pass, wrapping round
        for j in range(n):
            nxt = (j + 1) % n
            acc = avail(v[j], kk[j], a_acc * max(1.0 - (v[j] / v_top) ** 2, 0.0))
            v[nxt] = min(v[nxt], vl[nxt], math.sqrt(v[j] ** 2 + 2 * acc * dd[j]))
            if nxt == 0:
                break
        for j in range(n - 1, -1, -1):              # backward (braking) pass
            nxt = (j + 1) % n
            brk = avail(v[nxt], kk[nxt], a_brk)
            v[j] = min(v[j], math.sqrt(v[nxt] ** 2 + 2 * brk * dd[j]))
    out = np.empty(n)
    out[order] = v
    return out, v_lim, int(infeasible.sum())


# ---------------------------------------------------------------------------- all together
def _build(track: Track, calib: dict, p: dict, margin_nodes: np.ndarray, car_half: float):
    half_free = np.maximum(track.width / 2 - car_half - margin_nodes, 0.0)
    a = min_curvature_offsets(track, half_free, p["centre_weight"], p_max=p["p_max"],
                              smooth_weight=p["smooth_weight"])
    pts_nodes = track.nodes + a[:, None] * track.normals()
    xy, par = catmull_rom_closed(pts_nodes, p["spacing"])
    seg = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    # curvature over a +-2 m chord (about the car's length; same scale as the 2 m centreline nodes), +-1 m average
    kap = signed_curvature_closed(xy, k=max(1, int(round(2.0 / p["spacing"]))), smooth=max(1, int(round(1.0 / p["spacing"]))))
    return a, xy, par, seg, kap, speed_profile(kap, seg, calib, p)


def compute_raceline(track: Track, calib: dict, cfg: dict) -> Raceline:
    """Raceline with edge margin `margin`; where that line is tighter than full lock (narrow road + tight corner),
    the margin is set to 0 on the nodes within +-relax_window m of those samples and the line is solved again,
    so the car may use the whole road width (edge lines included) there and nowhere else."""
    p, car_half = cfg["raceline"], cfg["car"]["half_width"]
    margin_nodes = np.full(track.n, float(p["margin"]))
    a, xy, par, seg, kap, (v, v_lim, bad) = _build(track, calib, p, margin_nodes, car_half)
    relaxed = 0
    if bad and p["margin"] > 0:
        node_of = np.floor(par).astype(int) % track.n
        k_lock = abs(calib["steer"]["k_steer"])
        hot = np.unique(node_of[np.abs(kap) > k_lock])
        w = int(math.ceil(p["relax_window"] / (track.length() / track.n)))
        idx = (hot[:, None] + np.arange(-w, w + 1)[None, :]).ravel() % track.n
        trial = margin_nodes.copy()
        trial[idx] = 0.0
        r = _build(track, calib, p, trial, car_half)
        if r[5][2] < bad:                           # keep the relaxed line only if it really helps
            margin_nodes, relaxed = trial, int(len(np.unique(idx)))
            a, xy, par, seg, kap, (v, v_lim, bad) = r
    centred = 0
    for _ in range(3):
        # fallback: where the line is STILL tighter than full lock, pull it onto the centreline (+- centre_band m).
        # The min-curvature line can pinch turns of more than 180 deg (keyhole / lollipop hairpins of the folded
        # layouts) below the centreline's own radius; the centreline there is drivable (gen_track min_radius).
        if not bad:
            break
        node_of = np.floor(par).astype(int) % track.n
        hot = np.unique(node_of[np.abs(kap) > abs(calib["steer"]["k_steer"])])
        w = int(math.ceil(p["relax_window"] / (track.length() / track.n)))
        idx = np.unique((hot[:, None] + np.arange(-w, w + 1)[None, :]).ravel() % track.n)
        trial = margin_nodes.copy()
        trial[idx] = np.maximum(trial[idx], track.width / 2 - car_half - p["centre_band"])
        r = _build(track, calib, p, trial, car_half)
        if r[5][2] >= bad:
            break
        margin_nodes, centred = trial, centred + len(idx)
        a, xy, par, seg, kap, (v, v_lim, bad) = r
    s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    d = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    heading = np.arctan2(d[:, 1], d[:, 0])
    i = np.floor(par).astype(int) % track.n
    f = par - np.floor(par)
    j = (i + 1) % track.n
    offset = (1 - f) * a[i] + f * a[j]
    margin = np.minimum(margin_nodes[i], margin_nodes[j])
    lap = float(np.sum(seg / np.maximum(0.5 * (v + np.roll(v, -1)), 0.1)))
    params = {"aggression": p["aggression"], "margin": p["margin"], "car_half_width": car_half,
              "half_free": round(max(track.width / 2 - car_half - p["margin"], 0.0), 3), "relaxed_nodes": relaxed,
              "centred_nodes": centred,
              "spacing": p["spacing"], "v_max": p["v_max"], "steer_reserve": p["steer_reserve"],
              "seed": track.seed, "width": track.width, "source": track.source}
    return Raceline(s, xy, heading, kap, v, v_lim, offset, margin, float(seg.sum()), lap, bad, params)


# ---------------------------------------------------------------------------- plot
def plot(track: Track, rl: Raceline, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1, 1.25]})
    e1, e2 = track.edges()
    for e in (e1, e2):
        ax.fill(e[:, 0], e[:, 1], fill=False, ec="0.35", lw=1)
    ax.plot(*np.vstack([track.nodes, track.nodes[:1]]).T, "--", c="0.6", lw=0.8, label="centreline")
    seg = np.stack([rl.xy, np.roll(rl.xy, -1, axis=0)], axis=1)
    lc = LineCollection(seg, cmap="turbo", linewidths=2.5)
    lc.set_array(rl.v)
    ax.add_collection(lc)
    fig.colorbar(lc, ax=ax, fraction=0.04, label="target speed (m/s)")
    ax.plot(*track.nodes[0], "ks", ms=7, label="start (node 0)")
    t = track.nodes[1] - track.nodes[0]
    ax.annotate("", track.nodes[0] + 4 * t / np.linalg.norm(t), track.nodes[0], arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_aspect("equal")
    ax.legend(loc="best", fontsize=8)
    ax.set_title(title, fontsize=10)

    bx.plot(rl.s, rl.v_lim, c="0.7", lw=1, label="cornering limit")
    bx.plot(rl.s, rl.v, c="C0", lw=2, label="target speed")
    bx.set_xlabel("distance along the raceline (m)")
    bx.set_ylabel("speed (m/s)")
    bx.set_ylim(0, max(float(rl.v_lim.max()), 1) * 1.08)
    cx = bx.twinx()
    cx.plot(rl.s, rl.kappa, c="C3", lw=1, alpha=0.7, label="curvature")
    lim = max(float(np.abs(rl.kappa).max()), 1e-3) * 1.1
    cx.set_ylim(-lim, lim)
    cx.set_ylabel("signed curvature (1/m)", color="C3")
    bx.legend(loc="upper left", fontsize=8)
    bx.grid(alpha=0.3)
    bx.set_title(f"lap {rl.lap_time:.2f} s (model), mean {rl.length / rl.lap_time:.1f} m/s, "
                 f"infeasible {rl.infeasible}", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------- CLI
def plan_circuits(cfg: dict, split: str) -> list[tuple[int, dict]]:
    from donkey_seg_datagen.config import load_config as load_sim_config
    sim_cfg = load_sim_config(cfg["sim_config"])
    plan = Path(sim_cfg["output"]["dir"]) / split / "plan.json"
    if not plan.exists():
        raise SystemExit(f"{plan} not found")
    circuits = json.loads(plan.read_text(encoding="utf-8"))["circuits"]
    out = []
    for c in circuits:
        if c.get("seed") is None:
            continue
        out.append((int(c["seed"]), dict(c.get("overrides") or {})))
    return out


def add_layout_args(ap) -> None:
    ap.add_argument("--layout", choices=["default", "folded"], help="gen_track layout override (with --seeds)")
    ap.add_argument("--min-gap", type=float, help="gen_track min_gap override, m (with --seeds)")
    ap.add_argument("--max-gap", type=float, help="gen_track max_gap override, m (folded, with --seeds)")
    ap.add_argument("--min-radius", type=float, help="gen_track min_radius override, m (with --seeds)")


def cli_overrides(args) -> dict:
    ov = {"road_width": getattr(args, "road_width", None), "layout": getattr(args, "layout", None),
          "min_gap": getattr(args, "min_gap", None), "max_gap": getattr(args, "max_gap", None),
          "min_radius": getattr(args, "min_radius", None)}
    return {k: v for k, v in ov.items() if v is not None}


def check_sim(cfg: dict, seeds: list[int], road_width: float | None) -> None:
    """Compare the offline nodes (trackgen_ref) with the sim's gen_track return_nodes, after translating node 0."""
    from donkey_seg_datagen.config import load_config as load_sim_config
    from donkey_seg_datagen.simlink import SimLink
    from .session import load_circuit

    sim_cfg = load_sim_config(cfg["sim_config"])
    link = SimLink(sim_cfg, str(Path(sim_cfg["output"]["dir"]) / "_logs"))
    link.start()
    try:
        for seed in seeds:
            ov = {"road_width": str(road_width)} if road_width else {}
            _, info = load_circuit(link, sim_cfg, None, seed, ov)
            sim = Track.from_track_info(info)
            off = Track.from_seed(seed, cfg["trackgen_ref"], road_width)
            same_n = sim.n == off.n
            err = float(np.abs(off.to_world(sim.nodes[0]).nodes - sim.nodes).max()) if same_n else float("nan")
            ok = same_n and err < 0.01 and abs(sim.width - off.width) < 1e-3
            print(f"gen_s{seed}: nodes sim {sim.n} / offline {off.n}, max |diff| {err:.2e} m, width sim "
                  f"{sim.width:.3f} / offline {off.width:.3f}, sim node 0 at ({sim.nodes[0][0]:.2f}, "
                  f"{sim.nodes[0][1]:.2f}) -> {'OK' if ok else 'MISMATCH'}")
    finally:
        link.shutdown()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="drive.yaml")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--seeds", type=int, nargs="+")
    src.add_argument("--split", help="every generated circuit of <output.dir>/<split>/plan.json")
    ap.add_argument("--road-width", type=float, help="road_width override (with --seeds)")
    add_layout_args(ap)
    ap.add_argument("--aggression", type=float)
    ap.add_argument("--margin", type=float)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--save-json", action="store_true", help="also write <out_dir>/gen_s<seed>.json")
    ap.add_argument("--check-sim", action="store_true",
                    help="(with --seeds) compare the offline nodes with the sim's gen_track nodes; needs the sim")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.check_sim:
        if not args.seeds:
            ap.error("--check-sim needs --seeds")
        return check_sim(cfg, args.seeds, args.road_width)
    for k in ("aggression", "margin"):
        if getattr(args, k) is not None:
            cfg["raceline"][k] = getattr(args, k)
    calib = load_calib(cfg["calib_file"])
    out_dir = Path(cfg["raceline"]["out_dir"])
    todo = [(s, cli_overrides(args)) for s in args.seeds] if args.seeds else plan_circuits(cfg, args.split)
    print(f"aggression {cfg['raceline']['aggression']}, margin {cfg['raceline']['margin']} m "
          f"(+ car half width {cfg['car']['half_width']} m)")
    print(f"{'circuit':>12} {'width':>6} {'length':>7} {'min R':>6} {'free':>5} {'lap':>7} {'mean':>6} "
          f"{'vmin':>5} {'vmax':>5} {'bad':>4} {'m=0':>4}")
    rows = []
    for seed, rw in todo:
        tr = Track.from_seed(seed, cfg["trackgen_ref"], overrides=rw)
        rl = compute_raceline(tr, calib, cfg)
        k_c = np.abs(signed_curvature_closed(tr.nodes, 1, 0)).max()
        rows.append(rl)
        print(f"{'gen_s' + str(seed):>12} {tr.width:6.2f} {rl.length:7.1f} {1 / k_c:6.1f} "
              f"{rl.params['half_free']:5.2f} {rl.lap_time:6.2f}s {rl.length / rl.lap_time:6.1f} "
              f"{rl.v.min():5.1f} {rl.v.max():5.1f} {rl.infeasible:4d} {rl.params['relaxed_nodes']:4d}")
        if not args.no_plot:
            plot(tr, rl, out_dir / f"gen_s{seed}.png",
                 f"gen_s{seed}: width {tr.width:.1f} m, centreline {tr.length():.0f} m, raceline {rl.length:.0f} m")
        if args.save_json:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"gen_s{seed}.json").write_text(json.dumps(rl.to_dict()), encoding="utf-8")
    if len(rows) > 1:
        lt = np.array([r.lap_time for r in rows])
        ms = np.array([r.length / r.lap_time for r in rows])
        print(f"{len(rows)} circuits: lap {lt.min():.1f}..{lt.max():.1f} s, mean speed {ms.mean():.1f} m/s "
              f"({ms.min():.1f}..{ms.max():.1f}), infeasible samples {sum(r.infeasible for r in rows)}")
    if not args.no_plot:
        print(f"plots: {out_dir}")


if __name__ == "__main__":
    main()
