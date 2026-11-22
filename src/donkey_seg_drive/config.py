"""drive.yaml loading: defaults here, the YAML only overrides (unknown keys are an error).
Relative paths are resolved against the YAML's folder."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "calib_file": "drive_calib.json",
    "sim_config": "data_generation_config.yaml",
    "results_file": "drive_results.jsonl",
    "camera": {
        "vfov_deg": 90.0,            # Donkey prefab camera (cam_config fov = 0); calibrate measures f
    },
    "perception": {
        "threshold": 0.5,            # road probability
        "open_px": 3,                # remove false-road specks up to ~this size (px, odd)
        "close_px": 5,               # fill false-background holes up to ~this size (px, odd)
        "bev_res": 0.1,              # m per BEV cell
        "bev_x": 10.0,               # BEV covers x in [-bev_x, bev_x]
        "bev_z": [-3.0, 22.0],       # ... and z in this range (behind the camera = remembered road)
        "max_range": 18.0,           # ignore ground farther than this (a far row spans metres)
        "trace_step": 0.4,           # m between corridor cross-sections
        "gap_bridge": 0.8,           # m: holes shorter than this in a cross-section count as road
        "max_half_width": 9.0,       # m, cross-section half length
        "fit_lambda": 20.0,          # edge-curve smoothing strength (higher = smoother edges)
        "centre_lambda": 50.0,       # corridor centreline smoothing strength
        "fit_tolerance": 0.15,       # m the fitted edge may lie outside the measured one
        "max_jump": 1.0,             # m the corridor may shift sideways between sections
        "min_turn_radius": 2.5,      # m, the trace never turns tighter
        "max_trace": 20.0,           # m
        "max_blind_start": 3.0,      # m of unseen ground allowed between the car and the first section
    },
    "planner": {
        "aggression": 1.0,           # fraction of calibrated grip and braking used (speed / safety knob)
        "car_half_width": 0.78,      # m (car 1.55 m wide)
        "margin": 0.4,               # m extra clearance to the road edge
        "margin_per_speed": 0.03,    # + m per m/s
        "margin_per_m": 0.01,        # + m per m ahead (far road is less certain)
        "blind_radius": 3.0,         # m: be able to take a corner this tight right after the visible corridor
        "v_max": 0.0,                # m/s cap, 0 = calibrated top speed
        "v_crawl": 3.0,              # m/s when the corridor is too short to trust
        "steer_reserve": 0.95,       # curvature beyond this fraction of full lock (at speed) is unreachable -> crawl
        "min_corridor": 2.5,         # m
        "react_s": 0.3,              # target speed = min of the profile over the next react_s seconds
        "qp_iters": 120,
        "curvature_window": 2.4,     # m chord over which path curvature is measured (shorter = noisier)
    },
    "control": {
        "latency_s": 0.10,           # camera frame -> actuation (measured 0.08-0.13 s)
        "lookahead": [2.0, 0.25, 12.0],  # L = clip(a + b*v, a, c) metres
        "preview_s": 0.6,            # second pursuit target this many seconds of travel farther ...
        "preview_gain": 1.0,         # ... blended in (0..1) when it asks for a stronger turn the same way
        "axle_offset": 0.0,          # m from the rear axle forward to the camera ground point
        "steer_rate": 20.0,          # max steering change per second (full range = 2); the sim applies it next frame
        "k_int_gain": 0.5,           # yaw-rate loop: integral gain on (desired - measured) curvature
        "kp": 0.03, "ki": 0.02, "i_max": 3.0,   # per m/s of speed error
        "kb": 0.05, "brake_deadband": 3.0,     # brake when this many m/s too fast
        "lost_timeout_s": 1.0,       # no corridor for this long -> stop
    },
}

_PATH_KEYS = ("calib_file", "sim_config", "results_file")


def _merge(base: dict, over: dict, where: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k not in base:
            raise KeyError(f"drive config: unknown key '{where}{k}' (known: {', '.join(base)})")
        out[k] = _merge(base[k], v, f"{where}{k}.") if isinstance(base[k], dict) and isinstance(v, dict) else v
    return out


def load_config(path: str | Path | None = "drive.yaml") -> dict:
    user, base_dir = {}, Path.cwd()
    if path is not None and Path(path).exists():
        path = Path(path).resolve()
        user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        base_dir = path.parent
    cfg = _merge(DEFAULTS, user)
    for k in _PATH_KEYS:
        p = Path(cfg[k])
        cfg[k] = str(p if p.is_absolute() else (base_dir / p).resolve())
    return cfg
