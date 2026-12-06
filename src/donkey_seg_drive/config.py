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
    "trackgen_ref": "../sdsandbox/tools/trackgen_ref.py",   # offline twin of the sim's gen_track layout
    "camera": {
        "vfov_deg": 90.0,            # Donkey prefab camera (cam_config fov = 0); calibrate measures f
    },
    "car": {
        "half_width": 0.78,          # m (car 1.55 m wide): edge margin in lap scoring
    },
    "raceline": {                    # teacher raceline (raceline.py)
        "margin": 0.3,               # m kept between the car's side and the road edge (on top of car half width)
        "relax_window": 10.0,        # m around a corner tighter than full lock where the margin drops to 0 ...
        "centre_band": 0.25,         # ... and if still too tight there, the line is held within +- this of the centreline
        "aggression": 0.85,          # fraction of calibrated grip / traction / braking used by the speed profile
        "v_max": 0.0,                # m/s cap, 0 = calibrated top speed
        "v_crawl": 3.0,              # m/s floor (and the speed where the curvature cannot be steered)
        "steer_reserve": 0.9,        # fraction of full lock the speed profile plans with (understeer reach)
        "spacing": 0.5,              # m between raceline samples
        "centre_weight": 1.0e-3,     # tiny pull to the centre: unique line on straights
        "p_max": 8.0,                # 2 = plain min sum of curvature^2; higher = push down the sharpest corner (~min-max)
        "smooth_weight": 1.0,        # weight of the plain term next to the peak term (0 = wavy curvature)
        "out_dir": "out/raceline",   # plots / json
    },
    "states": {                      # road-state labels (states.py)
        "lookahead": 15.0,           # m of road ahead the label describes (~ what the camera shows)
        "r_straight": 40.0,          # m: gentler bends are flat out (sqrt(a_lat r) ~ top speed) -> not a corner
        "r_fast": 18.0,              # m: corner radius >= this = fast corner (~29 m/s at aggression 0.85)
        "r_tight": 8.0,              # m: radius < this = tight corner / hairpin (< ~20 m/s)
        "min_turn_deg": 15.0,        # a bend turning less than this in total is not a corner
        "min_run": 2.0,              # m: shorter label runs are merged into the previous label
        "min_visible": 3.0,          # m of a corner that must be in view before it counts (no flicker at the far end)
        "spacing": 0.5,              # m between centreline samples
        "out_dir": "out/states",
    },
    "teacher": {                     # expert driver + data recording (teacher.py)
        "out_dir": "teacher_data",   # <out_dir>/<split>/<circuit_id>/ (single tracks: <out_dir>/single/)
        "frames_per_circuit": 1200,  # 60 s at 20 Hz (~5-8 laps) per circuit with --split
        "exclude_seeds": [196815, 337499],   # no drivable line (hairpin tighter than full lock on a 4 m road)
        "max_infeasible": 10,        # raceline samples tighter than full lock above which a --split circuit is SKIPPED
        "latency_s": 0.05,           # pose predicted this far ahead (true delay 0.08-0.13 s; under-compensating is
                                     # the robust side: tested stable for true delays 0.05-0.15 s)
        "lookahead": [2.5, 0.15, 8.0],       # tracking distance L = clip(a + b v, a, c), m (gains 1/L^2, 2/L)
        "preview_s": 0.1,            # raceline curvature (feedforward) averaged over this much travel ahead
        "react_s": 0.3,              # target speed = min raceline speed over the next react_s seconds
        "speed_scale": 1.0,          # multiplies the raceline speed (the raceline already uses aggression)
        "off_road_m": 0.5,           # car centre this far outside the road edge -> reset_car
        "stuck_s": 4.0,              # slower than 1 m/s for this long -> reset_car
        "perturb": {                 # DART-like bursts on the EXECUTED command (labels stay clean)
            "rate_hz": 0.25,         # mean bursts per second (exponential gaps, ~every 4 s)
            "duration_s": [0.3, 0.9],
            "steer_amp": [0.10, 0.35],       # |steering offset|, random sign
            "throttle_p": 0.3,       # chance a burst also offsets the throttle ...
            "throttle_amp": [-0.4, 0.3],     # ... by this much (negative = lift / coast)
            "min_speed": 5.0,        # m/s: no bursts below
            "min_margin": 0.15,      # m: a burst stops when the car side gets this close to the road edge
        },
        "wander": {                  # --wander: SEGMENTATION data (views from off the road / across the track)
            "frame_step": 3,         # record every 3rd frame (single track; with --split the plan's frame_step)
            "p_out": 0.5,            # chance a new lateral target puts the car centre OUTSIDE the road ...
            "out_m": [0.5, 4.0],     # ... by this much beyond the edge
            "hold_m": [15.0, 40.0],  # metres a target is held before a new one is drawn
            "slope": 0.25,           # max change of the lateral offset per metre travelled
            "speed_scale": 0.6,      # x the raceline speed ...
            "v_min": 6.0,            # ... floored (m/s; the raceline's crawl points would stall the car) ...
            "v_max": 22.0,           # ... and capped (m/s)
            "reset_extra_m": 3.0,    # reset only beyond out_m[1] + this outside the road
            "burst": {               # look-away bursts (replace the perturbation settings in wander mode)
                "rate_hz": 0.12, "duration_s": [0.4, 1.2], "steer_amp": [0.4, 1.0], "throttle_p": 0.0,
                "min_speed": 4.0,
                "start_margin": -1.5,    # m: a burst only starts while the car side is at most 1.5 m off the road
                "min_margin": -3.0,      # m: ... and stops when it gets 3 m off (else frequent resets)
                "replace": True,     # the burst steering REPLACES the teacher's (the car really turns away)
            },
        },
    },
    "drivenet": {                    # mask -> steering + road state (drivenet.py, train_drivenet.py)
        "cache_dir": "cache_drive",  # decoded teacher frames (drive_data.py)
        "out_dir": "runs_drive",
        "segnet_run": "runs/20261203-022405_small_unet_aug",   # frozen segmentation model
        "segnet_checkpoint": "best.pt",
        "textures": "cache_v2/textures/textures.npy",            # background-noise textures of the seg training
        "manifest": None,            # balanced dataset manifest: train / val = its driving-cell tracks (overrides splits)
        "max_frames_per_track": 600, # with a manifest: first N frames of each recording (30 s; equal weight per track)
        "splits": ["train"],         # teacher splits trained on (e.g. [train, folded]); validation = circuits of the first
        "input": "pred",             # pred = SegNet's mask (the real setting) | gt = the sim's mask (ablation)
        "stack": 1,                  # masks per sample (this frame + k-1 before it)
        "val_circuits": "auto_per_surface",   # or a list of circuit ids
        "epochs": 30,
        "batch_size": 128,
        "num_workers": 12,           # live pipeline (mask_bank off): CPU augmentation workers; with the bank at most
                                     # mask_bank.read_workers are used. Windows: the script is guarded by __main__
        "mask_bank": {               # SegNet masks computed ONCE (drive_data.build_mask_bank): training reads them
            "variants": 4,           # augmented draws per train frame (x2 with the flip at training time); 0 = off:
                                     # SegNet + augmentation run live every epoch (CPU-bound, ~10x slower)
            "workers": 0,            # DataLoader workers while building (0 = all CPUs but one, at most 8)
            "read_workers": 4,       # training workers with the bank (they only read masks; each is a process)
            "batch_size": 256,
        },
        "lr": 1.0e-3,
        "weight_decay": 1.0e-4,
        "warmup_epochs": 1,
        "vt_loss_weight": 1.0,       # + w * MSE(target speed / 10 m/s) with vt_head
        "steer_loss_weight": 20.0,   # loss = w * MSE(steering) + weighted CE(state)
        "class_weight_cap": 5.0,
        "seed": 0,
        "model": {"crop_top": 40, "width_mult": 1.0, "dropout": 0.3, "speed_scale": 40.0,
                  "reduce": 0, "fc": 256, "head": 128,
                  "vt_head": True},  # + the teacher's target speed from the image (anticipation for the LSTM)   # size: see drivenet.py (small: reduce 16, fc 64, head 64)
        "augment": {"prop_on_road_p": 0.0},   # overrides of donkey_seg_train AugmentConfig (affine is always off;
                                     # no props ON the road: the teacher's steering never avoided obstacles)
    },
    "lstm": {                        # state sequence + speed -> throttle / brake (speed_lstm.py, train_lstm.py)
        "drivenet_run": None,        # DriveNet run whose outputs are the inputs (None = latest); its cache, val circuits
        "out_dir": "runs_lstm",
        "inputs": ["state", "vt", "speed"],   # state = DriveNet probabilities; vt = DriveNet's target speed
                                     # (needs a DriveNet with model.vt_head); + "steer" (|DriveNet steering|);
                                     # "state_gt" = the teacher's true state (oracle ablation, not drivable)
        "speed_input": "seq",        # "head": current speed at the output head only (anticipate from the state);
                                     # "seq": speed in the LSTM sequence (reads the teacher's actions back: late)
        "head_hidden": 32,           # MLP of the head (speed_input "head")
        "speed_scale": 40.0,         # m/s -> input scale
        "aug_features": True,        # also DriveNet features from augmented frames (train circuits) ...
        "aug_p": 0.5,                # ... used by this share of the training windows
        "window": 100,               # frames per window (5 s at 20 Hz) = the live history length
        "burn_in": 20,               # first outputs of a mid-sequence window are not scored (no history yet)
        "stride": 25,                # frames between training window starts
        "embed": 32, "hidden": 64, "layers": 1, "dropout": 0.1,
        "epochs": 40,
        "batch_size": 64,
        "num_workers": 0,            # windows are slices of in-memory arrays: workers do not pay off
        "lr": 2.0e-3,
        "weight_decay": 1.0e-4,
        "warmup_epochs": 1,
        "brake_weight": 2.0,         # loss weight of frames where the teacher brakes (~6 % of frames); 5 made the
                                     # model brake ~1.7x more often than the teacher in medium / tight corners
        "dagger": {                  # closed-loop training (lstm_replay.py): after the teacher epochs, the LSTM drives
            "rounds": 4,             # the replay on the train tracks, the teacher's speed controller labels each step
            "epochs": 10,            # at the model's own speed; rollouts join the training set. 0 rounds = off
            "lr_factor": 0.5,        # lr of the DAgger epochs (cosine, no warm-up)
        },
        "vtarget_weight": 0.5,       # auxiliary loss on the teacher's target speed (error / 10 m/s, squared)
        "seed": 0,
    },
    "live": {                        # live_drivenet
        "launch_s": 1.0,             # DETERMINISTIC launch (user's decision): after the start and after every reset
        "launch_throttle": 1.0,      # the LSTM's throttle / brake are replaced by this throttle (no brake) ...
        "launch_speed": 5.0,         # ... for launch_s seconds or until this speed (m/s); steering stays DriveNet's.
        "trace_dir": "out/live_traces",   # drive mode: one CSV per run, every frame (written as it goes)
                                     # launch_s 0 = off. The LSTM keeps receiving every frame meanwhile.
    },
    "control": {                     # low-level actuation of the teacher (control.py)
        "steer_rate": 20.0,          # max steering change per second (full range = 2); the sim applies it next frame
        "k_int_gain": 0.5,           # yaw-rate loop: integral gain on (desired - measured) curvature
        "kp": 0.03, "ki": 0.02, "i_max": 3.0,   # per m/s of speed error
        "kb": 0.05, "brake_deadband": 3.0,     # brake when this many m/s too fast
    },
}

_PATH_KEYS = ("calib_file", "sim_config", "results_file", "trackgen_ref")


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
    for sec in ("raceline", "states", "teacher"):
        p = Path(cfg[sec]["out_dir"])
        cfg[sec]["out_dir"] = str(p if p.is_absolute() else (base_dir / p).resolve())
    for k in ("cache_dir", "out_dir", "segnet_run", "textures"):
        p = Path(cfg["drivenet"][k])
        cfg["drivenet"][k] = str(p if p.is_absolute() else (base_dir / p).resolve())
    for k in ("out_dir", "drivenet_run"):
        if cfg["lstm"][k]:
            p = Path(cfg["lstm"][k])
            cfg["lstm"][k] = str(p if p.is_absolute() else (base_dir / p).resolve())
    if cfg["drivenet"]["manifest"]:
        p = Path(cfg["drivenet"]["manifest"])
        cfg["drivenet"]["manifest"] = str(p if p.is_absolute() else (base_dir / p).resolve())
    return cfg
