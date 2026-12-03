"""Road-state labels (single label per frame): what the road looks like over the next `lookahead` metres.

    python -m donkey_seg_drive.states --seeds 700001 700003         # label maps -> out/states/
    python -m donkey_seg_drive.states --split train                  # class balance over a plan (by time and distance)

The label describes the ROAD (centreline geometry), not the raceline, over the part the camera can see, so it is
something the mask can show. Classes (STATES):

    0 straight        no corner within the lookahead
    1 fast_corner     tightest visible corner radius >= r_fast          (corner speed >= ~sqrt(a_lat r_fast))
    2 medium_corner   r_tight <= radius < r_fast
    3 tight_corner    radius < r_tight (hairpins)
    4 chicane         two corners of opposite direction within the lookahead
    5 corner_exit     the car is past the apex of its corner and nothing else is visible: accelerate out

Corners are found once per track: the centreline is resampled (0.5 m), its curvature measured over a +-2 m chord;
a corner = a run with |kappa| > 1 / r_straight (gentler bends are flat out: sqrt(a_lat r_straight) ~ top speed),
split where the direction changes, kept only if it turns >= min_turn_deg in total. Precedence for a position s:
no corner in [s, s + lookahead] -> straight; opposite directions -> chicane; inside a corner past its apex and no
other corner visible -> corner_exit; otherwise the tightest radius of the visible corners (excluding the corner
being exited) sets fast / medium / tight. A corner counts as visible once >= min_visible m of it is in view
(before that only its smoothed entry is seen, which would flicker the label to a gentler class). Label runs
shorter than min_run m are merged into the previous one. Apex = middle of the corner's |kappa| >= 90 % plateau.

A car position is mapped to the nearest centreline sample (`label_at`). Training time only: the learned driver
predicts this class from the mask.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import load_config
from .geometry import load_calib
from .raceline import (add_layout_args, catmull_rom_closed, cli_overrides, compute_raceline, plan_circuits,
                       signed_curvature_closed)
from .track import Track

STATES = ("straight", "fast_corner", "medium_corner", "tight_corner", "chicane", "corner_exit")
STATE_COLOURS = ("#9e9e9e", "#2e7d32", "#f9a825", "#c62828", "#6a1b9a", "#1565c0")


@dataclass
class Corner:
    start: int        # first sample index (cyclic)
    end: int          # last sample index (inclusive, may be < start when wrapping)
    apex: int         # sample of max |kappa|
    sign: int         # +1 / -1 (direction of turn, + = toward +normal)
    radius: float     # min radius in the corner, m
    turn_deg: float   # total turning angle, deg


@dataclass
class RoadStates:
    s: np.ndarray          # (M,) centreline arc length
    xy: np.ndarray         # (M, 2) centreline samples
    kappa: np.ndarray      # (M,) signed centreline curvature
    corner_id: np.ndarray  # (M,) index into corners, -1 = not in a corner
    label: np.ndarray      # (M,) int, index into STATES
    corners: list[Corner]
    ds: float
    params: dict

    def label_at(self, x: float, z: float, hint: int | None = None, search: int = 60) -> tuple[int, int]:
        """(label, sample index) of the centreline sample nearest to (x, z). With `hint` (the previous index)
        only +-search samples around it are checked (fast, and never jumps across the track)."""
        if hint is None:
            idx = np.arange(len(self.s))
        else:
            idx = (hint + np.arange(-search, search + 1)) % len(self.s)
        d = np.sum((self.xy[idx] - np.array([x, z])) ** 2, axis=1)
        i = int(idx[int(np.argmin(d))])
        return int(self.label[i]), i


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Cyclic runs of True as (start, end) inclusive."""
    n = len(mask)
    if mask.all():
        return [(0, n - 1)]
    if not mask.any():
        return []
    shift = int(np.argmin(mask))                    # start scanning at a False sample: no run wraps the scan
    out, i = [], 0
    while i < n:
        j = (shift + i) % n
        if mask[j]:
            k = i
            while k + 1 < n and mask[(shift + k + 1) % n]:
                k += 1
            out.append((j, (shift + k) % n))
            i = k + 1
        else:
            i += 1
    return out


def _span(start: int, end: int, n: int) -> np.ndarray:
    return np.arange(start, start + (end - start) % n + 1) % n


def find_corners(kappa: np.ndarray, ds: float, p: dict) -> tuple[list[Corner], np.ndarray]:
    n = len(kappa)
    k_str = 1.0 / p["r_straight"]
    sign = np.sign(kappa) * (np.abs(kappa) > k_str)
    corners: list[Corner] = []
    for sg in (1, -1):
        for a, b in _runs(sign == sg):
            idx = _span(a, b, n)
            turn = math.degrees(float(np.abs(kappa[idx]).sum() * ds))
            if turn < p["min_turn_deg"]:
                continue
            ak = np.abs(kappa[idx])
            top = np.flatnonzero(ak >= 0.9 * ak.max())          # constant-radius arcs: apex = middle of the plateau
            apex = int(idx[int(round(0.5 * (top[0] + top[-1])))])
            corners.append(Corner(a, b, apex, sg, 1.0 / float(np.abs(kappa[idx]).max()), turn))
    corners.sort(key=lambda c: c.start)
    cid = np.full(n, -1)
    for i, c in enumerate(corners):
        cid[_span(c.start, c.end, n)] = i
    return corners, cid


def merge_short_runs(labels: np.ndarray, min_len: int) -> np.ndarray:
    """Cyclic: label runs shorter than min_len samples take the label of the run before them (no flicker)."""
    out = labels.copy()
    n = len(out)
    for _ in range(3):
        change = np.flatnonzero(out != np.roll(out, 1))
        if len(change) <= 1:
            break
        merged = False
        for a, b in zip(change, np.roll(change, -1)):
            length = (b - a) % n or n
            if length < min_len:
                out[_span(a, (b - 1) % n, n)] = out[(a - 1) % n]
                merged = True
        if not merged:
            break
    return out


def road_states(track: Track, cfg: dict) -> RoadStates:
    p = cfg["states"]
    xy, _ = catmull_rom_closed(track.nodes, p["spacing"])
    seg = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    ds = float(seg.mean())
    s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    kap = signed_curvature_closed(xy, k=max(1, int(round(2.0 / ds))), smooth=max(1, int(round(1.0 / ds))))
    corners, cid = find_corners(kap, ds, p)
    n = len(s)
    look = max(1, int(round(p["lookahead"] / ds)))
    labels = np.zeros(n, dtype=np.int64)
    min_vis = max(1, int(round(p["min_visible"] / ds)))
    for i in range(n):
        win = cid[(i + np.arange(look + 1)) % n]
        cur = int(cid[i])
        # corners in view, in order; one that only just entered the view (< min_visible m of it) is not yet "seen"
        seen = [c for c in dict.fromkeys(int(c) for c in win if c >= 0) if c == cur or (win == c).sum() >= min_vis]
        if not seen:
            labels[i] = 0
            continue
        past_apex = cur >= 0 and (i - corners[cur].apex) % n < (corners[cur].end - corners[cur].apex) % n + 1 \
            and i != corners[cur].apex
        ahead = [c for c in seen if not (c == cur and past_apex)]
        if len({corners[c].sign for c in seen}) > 1 and len(ahead) >= 1:
            labels[i] = 4                                                # chicane / S
        elif not ahead:
            labels[i] = 5                                                # corner exit
        else:
            r = min(corners[c].radius for c in ahead)                     # the corner's true (arc) radius
            labels[i] = 1 if r >= p["r_fast"] else (2 if r >= p["r_tight"] else 3)
    labels = merge_short_runs(labels, max(1, int(round(p["min_run"] / ds))))
    params = dict(p, seed=track.seed, width=track.width)
    return RoadStates(s, xy, kap, cid, labels, corners, ds, params)


# ---------------------------------------------------------------------------- plots
def plot(track: Track, rs: RoadStates, rl, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cmap = ListedColormap(STATE_COLOURS)
    fig = plt.figure(figsize=(15, 6.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[4, 1])
    ax = fig.add_subplot(gs[:, 0])
    cx = fig.add_subplot(gs[0, 1])
    bx = fig.add_subplot(gs[1, 1], sharex=cx)
    for e in track.edges():
        ax.fill(e[:, 0], e[:, 1], fill=False, ec="0.35", lw=1)
    seg = np.stack([rs.xy, np.roll(rs.xy, -1, axis=0)], axis=1)
    lc = LineCollection(seg, cmap=cmap, linewidths=5)
    lc.set_array(rs.label.astype(float))
    lc.set_clim(-0.5, len(STATES) - 0.5)
    ax.add_collection(lc)
    if rl is not None:
        ax.plot(*np.vstack([rl.xy, rl.xy[:1]]).T, c="k", lw=0.7, alpha=0.6, label="raceline")
    for i, c in enumerate(rs.corners):
        ax.annotate(f"C{i} R{c.radius:.0f}", rs.xy[c.apex], fontsize=7, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.7, lw=0))
    ax.plot(*track.nodes[0], "ks", ms=7)
    t = track.nodes[1] - track.nodes[0]
    ax.annotate("", track.nodes[0] + 4 * t / np.linalg.norm(t), track.nodes[0], arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.legend(handles=[Patch(color=STATE_COLOURS[i], label=n) for i, n in enumerate(STATES)], fontsize=7, loc="best")

    cx.plot(rs.s, rs.kappa, c="k", lw=1)
    for r, ls, name in ((rs.params["r_straight"], ":", "r_straight"), (rs.params["r_fast"], "--", "r_fast"),
                        (rs.params["r_tight"], "-.", "r_tight")):
        for sg in (1, -1):
            cx.axhline(sg / r, c="0.5", lw=0.7, ls=ls, label=f"1/{name}" if sg > 0 else None)
    for i, c in enumerate(rs.corners):
        cx.annotate(f"C{i}", (rs.s[c.apex], rs.kappa[c.apex]), fontsize=7, ha="center",
                    va="bottom" if c.sign > 0 else "top")
    lim = max(float(np.abs(rs.kappa).max()), 1.0 / rs.params["r_tight"]) * 1.15
    cx.set_ylim(-lim, lim)
    cx.set_ylabel("centreline curvature (1/m)")
    cx.legend(fontsize=7, loc="upper right")
    cx.grid(alpha=0.3)
    bx.imshow(rs.label[None, :], aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(STATES) - 0.5,
              extent=(rs.s[0], rs.s[-1] + rs.ds, 0, 1), interpolation="nearest")
    bx.set_yticks([])
    bx.set_xlabel(f"distance along the centreline (m); label = road over the next {rs.params['lookahead']:.0f} m")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def time_weights(rs: RoadStates, rl) -> np.ndarray:
    """Seconds the teacher spends at each centreline sample (raceline time mapped to the nearest sample):
    proportional to the number of frames a fixed-rate camera records there."""
    w = np.zeros(len(rs.s))
    dt = np.linalg.norm(np.roll(rl.xy, -1, axis=0) - rl.xy, axis=1) / np.maximum(rl.v, 0.1)
    hint = None
    for (x, z), t in zip(rl.xy, dt):
        _, hint = rs.label_at(x, z, hint)
        w[hint] += t
    return w


def plot_balance(counts_t: np.ndarray, counts_d: np.ndarray, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(STATES))
    ax.bar(x - 0.2, 100 * counts_t / counts_t.sum(), 0.4, color=STATE_COLOURS, label="by time (= frames)")
    ax.bar(x + 0.2, 100 * counts_d / counts_d.sum(), 0.4, color=STATE_COLOURS, alpha=0.45, hatch="//",
           label="by distance")
    ax.set_xticks(x, STATES)
    ax.set_ylabel("%")
    ax.legend()
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="drive.yaml")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--seeds", type=int, nargs="+")
    src.add_argument("--split", help="every generated circuit of <output.dir>/<split>/plan.json")
    ap.add_argument("--road-width", type=float)
    add_layout_args(ap)
    ap.add_argument("--no-plot", action="store_true", help="no per-track plots (the balance plot is always written)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    calib = load_calib(cfg["calib_file"])
    out_dir = Path(cfg["states"]["out_dir"])
    todo = [(s, cli_overrides(args)) for s in args.seeds] if args.seeds else plan_circuits(cfg, args.split)
    p = cfg["states"]
    print(f"lookahead {p['lookahead']} m, r_straight {p['r_straight']} m, r_fast {p['r_fast']} m, "
          f"r_tight {p['r_tight']} m, min turn {p['min_turn_deg']} deg")
    print(f"{'circuit':>12} {'corners':>7}  " + " ".join(f"{n[:10]:>10}" for n in STATES) + "   (% of time)")
    tot_t, tot_d = np.zeros(len(STATES)), np.zeros(len(STATES))
    for seed, rw in todo:
        tr = Track.from_seed(seed, cfg["trackgen_ref"], overrides=rw)
        rs = road_states(tr, cfg)
        rl = compute_raceline(tr, calib, cfg)
        w = time_weights(rs, rl)
        ct = np.bincount(rs.label, weights=w, minlength=len(STATES))
        cd = np.bincount(rs.label, minlength=len(STATES)) * rs.ds
        tot_t += ct
        tot_d += cd
        print(f"{'gen_s' + str(seed):>12} {len(rs.corners):7d}  " + " ".join(f"{100 * x / ct.sum():10.1f}" for x in ct))
        if not args.no_plot:
            plot(tr, rs, rl, out_dir / f"gen_s{seed}.png",
                 f"gen_s{seed}: width {tr.width:.1f} m, {len(rs.corners)} corners, label = road over the next "
                 f"{p['lookahead']:.0f} m")
    print(f"{'ALL time %':>20}  " + " ".join(f"{100 * x / tot_t.sum():10.1f}" for x in tot_t))
    print(f"{'ALL dist %':>20}  " + " ".join(f"{100 * x / tot_d.sum():10.1f}" for x in tot_d))
    name = args.split or "seeds"
    plot_balance(tot_t, tot_d, out_dir / f"balance_{name}.png",
                 f"road-state balance, {len(todo)} circuits ({name}), teacher at aggression {cfg['raceline']['aggression']}")
    print(f"plots: {out_dir}")


if __name__ == "__main__":
    main()
