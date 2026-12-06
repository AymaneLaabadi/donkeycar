"""Closed-loop replay of the speed LSTM (no simulator): the LSTM drives the speed along recorded teacher sequences.

Why: the offline metrics replay the TEACHER's trajectory, where the model never pays for its own mistakes. When the
LSTM drives, its own speed is what it sees next (too slow in a corner -> a state it never saw -> slower still; its
own acceleration on a straight -> "keep going" -> late braking). The replay measures that, and DAgger trains on it.

    position x along a recorded sequence (distance = integral of the teacher's speed)
    road seen at x  = the DriveNet features of the teacher frame recorded at the same distance (the view from a
                      given place barely depends on the speed; steering is not replayed)
    car             = longitudinal model fitted on the teacher data (fit_plant): a = f(throttle, brake, v), the
                      command acting one frame later (R^2 ~0.89; the teacher's own controller replayed through it
                      reproduces the recorded lap time to 0.1 % and the per-state speeds to 2 %)
    labels (DAgger) = what the teacher's speed controller (control.Controller.speed: feed-forward + PI, brake when
                      too fast) commands at the MODEL's speed, toward the teacher's target speed at that place

Metrics (closed_loop): lap time / teacher's, mean speed per teacher road state / teacher's, overspeed at corner
entries (first 0.5 s of every medium / tight corner or chicane: model speed - teacher speed at the same place),
speed_err = mean |v_model - v_teacher| / mean v_teacher along the distance (both too slow and too fast count).
"""

from __future__ import annotations

import json

import numpy as np
import torch

from .control import Controller
from .speed_lstm import feature_matrix, sequences, speed_columns
from .states import STATES

CORNERS = [STATES.index(s) for s in ("medium_corner", "tight_corner", "chicane")]


def fit_plant(lab: dict) -> np.ndarray:
    """Least squares on the teacher recordings: dv/dt(t) = C . [thr, brk, v, v thr, v^2, 1] with the command of
    frame t-1 (the sim applies a command on the next frame), within uninterrupted sequences."""
    s, v = lab["seq"], lab["speed"].astype(np.float64)
    a = (np.r_[v[1:], 0.0] - v) * 20.0
    thr, brk = np.r_[0.0, lab["throttle"][:-1]], np.r_[0.0, lab["brake"][:-1]]
    ok = np.r_[False, s[1:] == s[:-1]] & np.r_[s[1:] == s[:-1], False]
    X = np.stack([thr, brk, v, v * thr, v * v, np.ones_like(v)], 1)
    coef, *_ = np.linalg.lstsq(X[ok], a[ok], rcond=None)
    return coef


def accel(coef: np.ndarray, thr, brk, v):
    return coef[0] * thr + coef[1] * brk + coef[2] * v + coef[3] * v * thr + coef[4] * v * v + coef[5]


@torch.no_grad()
def rollout(model, lc: dict, lab: dict, seqs: list[np.ndarray], feats: list[np.ndarray], device, coef: np.ndarray,
            ctl_cfg: dict | None = None, calib: dict | None = None, max_factor: float = 3.0) -> list[dict]:
    """Drive every sequence at once (one batch). feats[b]: the N x F feature matrix sequence b reads (clean or
    augmented); its speed column(s) are replaced by the model's own speed. With ctl_cfg / calib, the teacher's
    controller labels every step. -> per sequence {frames, v, x (L x F), y (L x 3: throttle, brake, v_target)}."""
    model.eval()
    B, W = len(seqs), int(lc["window"])
    vcols = speed_columns(lc["inputs"])
    dist = [np.r_[0.0, np.cumsum(lab["speed"][s][:-1]) / 20.0] for s in seqs]
    v = np.array([float(lab["speed"][s[0]]) for s in seqs])
    pos = np.zeros(B)
    cmd = np.zeros((B, 2))
    ctl = [Controller(ctl_cfg, calib) for _ in range(B)] if ctl_cfg is not None else None
    out = [{"frames": [], "v": [], "x": [], "y": []} for _ in range(B)]
    live = np.ones(B, bool)
    hist: list[np.ndarray] = []
    F = feats[0].shape[1]
    for _ in range(int(max_factor * max(len(s) for s in seqs))):
        k = np.array([min(np.searchsorted(dist[b], pos[b]), len(seqs[b]) - 1) for b in range(B)])
        fr = np.array([seqs[b][k[b]] for b in range(B)])
        x = np.zeros((B, F), np.float32)
        for b in range(B):
            x[b] = feats[b][fr[b]]
        if vcols:
            x[:, vcols] = (v / lc["speed_scale"]).astype(np.float32)[:, None]
        hist.append(x)
        hist = hist[-W:]
        th, br, _ = model(torch.from_numpy(np.stack(hist, 1)).to(device))
        thr, brk = th[:, -1].float().cpu().numpy(), br[:, -1].float().cpu().numpy()
        for b in np.flatnonzero(live):
            o = out[b]
            o["frames"].append(fr[b])
            o["v"].append(v[b])
            o["x"].append(x[b])
            if ctl is not None:
                vt = float(lab["v_target"][fr[b]])
                t_, b_ = ctl[b].speed(vt, float(v[b]), 0.05)
                o["y"].append((t_, b_, vt))
        a = accel(coef, cmd[:, 0], cmd[:, 1], v)
        cmd = np.stack([thr, brk], 1)
        v = np.maximum(0.0, v + a / 20.0)
        pos = pos + v / 20.0
        live &= np.array([pos[b] < dist[b][-1] for b in range(B)])
        if not live.any():
            break
    for o in out:
        o["frames"] = np.array(o["frames"], np.int64)
        o["v"] = np.array(o["v"], np.float32)
        o["x"] = np.stack(o["x"]).astype(np.float32)
        o["y"] = np.array(o["y"], np.float32) if o["y"] else None
    return out


def closed_loop(model, lc: dict, lab: dict, idx: np.ndarray, feats: np.ndarray, device, coef: np.ndarray,
                min_len: int = 200) -> dict:
    """Replay metrics over the sequences of idx (see the module doc)."""
    seqs = [s for s in sequences(lab, idx) if len(s) >= min_len]
    ro = rollout(model, lc, lab, seqs, [feats] * len(seqs), device, coef)
    fi = np.concatenate([o["frames"] for o in ro])
    vm = np.concatenate([o["v"] for o in ro]).astype(np.float64)
    vt = lab["speed"][fi].astype(np.float64)
    st = lab["state"][fi]
    entries = []
    for o in ro:
        c = np.isin(lab["state"][o["frames"]], CORNERS)
        for e in np.flatnonzero(c[1:] & ~c[:-1]) + 1:
            entries.append(float((o["v"][e:e + 10] - lab["speed"][o["frames"][e:e + 10]]).max()))
    ent = np.array(entries) if entries else np.zeros(1)
    return {"sequences": len(seqs),
            "time_ratio": round(sum(len(o["frames"]) for o in ro) / sum(len(s) for s in seqs), 4),
            "speed_err": round(float(np.abs(vm - vt).mean() / vt.mean()), 4),
            "speed_ratio": {STATES[k]: round(float(vm[st == k].mean() / max(vt[st == k].mean(), 1e-6)), 3)
                            for k in range(len(STATES)) if (st == k).any()},
            "corner_entries": len(entries),
            "entry_overspeed_median": round(float(np.median(ent)), 2),
            "entry_overspeed_gt3": round(float((ent > 3).mean()), 3),
            "entry_overspeed_gt6": round(float((ent > 6).mean()), 3)}


def report_closed_loop(c: dict, log=print) -> None:
    sr = "  ".join(f"{k} {v:.2f}" for k, v in c["speed_ratio"].items())
    log(f"  closed-loop replay ({c['sequences']} val sequences, the LSTM drives the speed): lap time x"
        f"{c['time_ratio']:.3f} of the teacher's, speed error {100 * c['speed_err']:.1f} %\n"
        f"    speed / teacher's per road state: {sr}\n"
        f"    corner entries ({c['corner_entries']}): overspeed median {c['entry_overspeed_median']:+.1f} m/s, "
        f"> 3 m/s {100 * c['entry_overspeed_gt3']:.0f} %, > 6 m/s {100 * c['entry_overspeed_gt6']:.0f} %")


def load_calib(path) -> dict:
    return json.loads(open(path, encoding="utf-8").read())
