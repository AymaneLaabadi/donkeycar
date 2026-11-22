"""Measure everything the driver needs, in the sim, and write drive_calib.json.

    python -m donkey_seg_drive.calibrate [--config drive.yaml]

1. Camera. gen_track puts the car centred and aligned on the longest straight. With a straight road of
   known width W (road_width override), the mask width per row is w(v) = W cos(theta) (v - v_h) / h: a line
   fit gives the horizon v_h and h / cos(theta). The focal length comes from the vertical FOV and is
   cross-checked by yawing the car: the straight's vanishing point moves to u = cx -+ f tan(psi) / cos(theta).
   The same test gives the sign convention of yaw (+ = right turn?).
2. Steering. Constant steering at low speed: curvature = d(yaw) / d(distance) -> k_steer (1/m per unit),
   then small steering at increasing speed -> understeer gradient K_us (kappa = k_steer s / (1 + K_us v^2)).
3. Dynamics. Speed reached per throttle (feedforward table), top speed, acceleration, full-brake
   deceleration, and lateral acceleration on full-lock circles at increasing throttle (grip limit).
Calibration uses the sim's own mask and pos_* telemetry (it is a measurement, like a test bench).
All results are in world units (telemetry speed/pos are converted with geometry.to_world).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from donkey_seg_datagen.config import load_config as load_sim_config
from donkey_seg_datagen.masks import decode_seg
from donkey_seg_datagen.simlink import SimLink, SimSetupError

from .config import load_config
from .geometry import CameraModel, to_world

SEED = 424242
WIDTHS = (4.0, 7.0, 10.0, 13.0)


# ---------------------------------------------------------------------------- sim helpers
def drive_for(link: SimLink, seconds: float, steer=0.0, throttle=0.0, brake=0.0, hold_yaw=None) -> list[dict]:
    """Send a constant command (or a heading hold) for `seconds`; returns the telemetry received."""
    out, t_end = [], time.time() + seconds
    while time.time() < t_end:
        _, msg = link.next_frame()
        out.append(to_world(msg))                      # speed / pos in world metres
        s = steer if hold_yaw is None else hold_yaw(msg)
        link.control(s, throttle, brake)
    return out


def stop(link: SimLink, seconds: float = 1.5) -> list[dict]:
    return drive_for(link, seconds, 0.0, 0.0, 1.0)


def yaw_unwrap(msgs) -> np.ndarray:
    return np.unwrap(np.radians([float(m["yaw"]) for m in msgs]))


def path_len(msgs) -> np.ndarray:
    p = np.array([[float(m["pos_x"]), float(m["pos_z"])] for m in msgs])
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def times(msgs) -> np.ndarray:
    return np.array([float(m["time"]) for m in msgs])


# ---------------------------------------------------------------------------- mask geometry
def row_edges(mask: np.ndarray, cx: float):
    """Per row: the road run containing (or nearest) column cx, not touching the image border."""
    h, w = mask.shape
    vs, ls, rs = [], [], []
    for v in range(h):
        row = mask[v].astype(np.int8)
        d = np.diff(np.concatenate([[0], row, [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        if not len(starts):
            continue
        k = int(np.argmin([0 if a <= cx < b else min(abs(a - cx), abs(b - cx)) for a, b in zip(starts, ends)]))
        a, b = starts[k], ends[k]
        if a == 0 or b == w or b - a < 4:
            continue
        vs.append(v + 0.5)
        ls.append(float(a))
        rs.append(float(b))
    return np.array(vs), np.array(ls), np.array(rs)


def robust_line(x: np.ndarray, y: np.ndarray, tol: float = 1.0, iters: int = 5):
    keep = np.ones(len(x), bool)
    for _ in range(iters):
        a, b = np.polyfit(x[keep], y[keep], 1)
        r = np.abs(y - (a * x + b))
        new = r < max(tol, 2.5 * np.median(r[keep]))
        if new.sum() < 6 or (new == keep).all():
            break
        keep = new
    return a, b, keep


def near_rows(vs, frac=0.55):
    """Bottom part of the measured rows (the straight is certainly straight close to the car)."""
    if not len(vs):
        return np.zeros(0, bool)
    cut = vs.max() - frac * (vs.max() - vs.min())
    return vs >= cut


def mean_mask(msgs) -> np.ndarray:
    return (np.mean([decode_seg(m["image_seg"]) for m in msgs[-5:]], axis=0) > 0.5)


# ---------------------------------------------------------------------------- 1 camera
def calibrate_camera(link: SimLink, cfg: dict, cam_cfg: dict, log) -> tuple[CameraModel, dict]:
    W, H = int(cam_cfg["img_w"]), int(cam_cfg["img_h"])
    cx, cy = W / 2, H / 2
    f_fov = (H / 2) / math.tan(math.radians(cfg["camera"]["vfov_deg"]) / 2)
    fits = []
    for width in WIDTHS:
        info = link.gen_track(SEED, {"road_width": width})
        mask = mean_mask(stop(link, 1.5))
        vs, ls, rs = row_edges(mask, cx)
        sel = near_rows(vs)
        s, b, keep = robust_line(vs[sel], rs[sel] - ls[sel])
        v_h = -b / s
        centre = float(np.median(((ls + rs) / 2)[sel][keep]))
        fits.append({"road_width": info["road_width"], "slope": s, "v_h": v_h, "rows": int(keep.sum()),
                     "centre_col": centre})
        log(f"  straight w={info['road_width']:5.2f} m: {keep.sum():3d} rows, px width = {s:.3f} (v - {v_h:.2f}), "
            f"road centre col {centre:.1f} (cx {cx})")
    v_h = float(np.median([fi["v_h"] for fi in fits]))

    # focal length check: yaw the car on the straight, measure the vanishing point
    ests, yaw_sign = [], None
    for steer in (0.6, -0.6):
        link.gen_track(SEED, {"road_width": 10.0})
        before = stop(link, 1.2)
        drive_for(link, 0.7, steer, 0.35)
        after = stop(link, 2.0)
        dyaw = float(np.degrees(np.unwrap(np.radians([float(before[-1]["yaw"]), float(after[-1]["yaw"])]))[1])
                     - float(before[-1]["yaw"]))
        mask = mean_mask(after)
        vs, ls, rs = row_edges(mask, cx)
        sel = near_rows(vs, 0.45)
        if sel.sum() < 8 or abs(dyaw) < 3:
            log(f"  yaw check steer {steer:+.1f}: not enough signal (dyaw {dyaw:.1f} deg), skipped")
            continue
        al, bl, _ = robust_line(vs[sel], ls[sel])
        ar, br, _ = robust_line(vs[sel], rs[sel])
        v_vp = (br - bl) / (al - ar)
        u_vp = al * v_vp + bl
        right_turn = u_vp < cx                     # the road now lies to the left of the heading
        sgn = (1 if dyaw > 0 else -1) * (1 if right_turn else -1)
        yaw_sign = sgn if yaw_sign is None else yaw_sign
        psi = abs(math.radians(dyaw))
        f = f_fov
        for _ in range(20):                        # theta depends on f: fixed point
            th = math.atan((cy - v_h) / f)
            f = abs(u_vp - cx) * math.cos(th) / math.tan(psi)
        ests.append(f)
        log(f"  yaw check steer {steer:+.1f}: dyaw {dyaw:+6.2f} deg, vanishing point ({u_vp:6.1f}, {v_vp:5.1f}) "
            f"[horizon {v_h:.1f}] -> f = {f:.1f} px (FOV {cfg['camera']['vfov_deg']} deg -> {f_fov:.1f} px), "
            f"{'right' if right_turn else 'left'} turn")
    f = float(np.median(ests)) if ests else f_fov
    if ests and abs(f - f_fov) / f_fov > 0.15:
        log(f"  WARNING: measured f {f:.1f} px is far from the FOV value {f_fov:.1f}; using the measured one")
    pitch = math.atan((cy - v_h) / f)
    hs = [fi["road_width"] * math.cos(pitch) / fi["slope"] for fi in fits]
    cam = CameraModel(W, H, f, cx, cy, float(np.median(hs)), pitch)
    log(f"  camera: f {cam.f:.1f} px, pitch {math.degrees(pitch):.2f} deg, height {cam.cam_height:.3f} m "
        f"(per width: {', '.join(f'{x:.3f}' for x in hs)}), horizon row {cam.v_horizon:.1f}")
    # validation: width of every straight in metres from the projected mask edges
    errs = []
    for fi in fits:
        for v in (cam.v_horizon + 12, cam.v_horizon + 30, H - 2):
            wpx = fi["slope"] * (v - fi["v_h"])
            x0, _ = cam.image_to_ground(cx - wpx / 2, v)
            x1, z = cam.image_to_ground(cx + wpx / 2, v)
            errs.append((x1 - x0) / fi["road_width"] - 1)
    log(f"  check: projected road width error {100 * np.mean(np.abs(errs)):.1f} % mean, {100 * np.max(np.abs(errs)):.1f} % max")
    return cam, {"straights": fits, "f_fov": f_fov, "f_yaw_estimates": ests, "yaw_sign": yaw_sign or 1,
                 "width_error_mean": float(np.mean(np.abs(errs)))}


# ---------------------------------------------------------------------------- 2 steering
def calibrate_steering(link: SimLink, yaw_sign: int, log) -> dict:
    tests = []
    for steer in (0.5, 1.0, -0.5, -1.0):
        link.reset_car()
        stop(link, 1.2)
        msgs = drive_for(link, 3.5, steer, 0.3)
        t = times(msgs)
        m = [x for x, tt in zip(msgs, t) if tt > t[0] + 1.5]
        k = yaw_sign * (yaw_unwrap(m)[-1] - yaw_unwrap(m)[0]) / max(path_len(m)[-1], 1e-3)
        v = float(np.mean([float(x["speed"]) for x in m]))
        tests.append({"steer": steer, "kappa": float(k), "speed": v})
        log(f"  steer {steer:+.1f}: curvature {k:+.4f} 1/m (radius {1 / max(abs(k), 1e-6):.2f} m) at {v:.2f} m/s")
    k_steer = float(np.median([x["kappa"] / x["steer"] for x in tests]))
    log(f"  k_steer = {k_steer:+.4f} 1/m per unit steering (min radius {1 / abs(k_steer):.2f} m)")

    # 2b. understeer: achieved curvature falls with speed, kappa = k_steer * steer / (1 + K_us v^2)
    us = []
    for steer in (0.15, 0.3):
        for thr in (0.3, 0.5, 0.7, 1.0):
            link.reset_car()
            stop(link, 1.0)
            msgs = drive_for(link, 5.0, steer, thr)
            t = times(msgs)
            m = [x for x, tt in zip(msgs, t) if tt > t[-1] - 2.0]
            v = float(np.mean([float(x["speed"]) for x in m]))
            k = yaw_sign * (yaw_unwrap(m)[-1] - yaw_unwrap(m)[0]) / max(path_len(m)[-1], 1e-3)
            ratio = k / (k_steer * steer)
            us.append({"steer": steer, "throttle": thr, "speed": v, "kappa": float(k), "ratio": float(ratio)})
            log(f"  steer {steer:.2f} at {v:4.2f} m/s: curvature {k:+.3f} 1/m = {100 * ratio:3.0f} % of the low-speed value")
    vv = np.array([u["speed"] for u in us]) ** 2
    y = np.array([1 / max(u["ratio"], 0.05) - 1 for u in us])
    k_us = float(max(np.sum(vv * y) / np.sum(vv * vv), 0.0))          # least squares through the origin
    log(f"  understeer gradient K_us = {k_us:.4f} s2/m2 (at 15 m/s: {100 / (1 + 225 * k_us):.0f} %, "
        f"at 35 m/s: {100 / (1 + 1225 * k_us):.0f} % of the commanded curvature)")
    stop(link, 1.0)
    return {"k_steer": k_steer, "yaw_sign": yaw_sign, "k_us": k_us, "tests": tests, "understeer_tests": us}


# ---------------------------------------------------------------------------- 3 dynamics
def calibrate_dynamics(link: SimLink, steer: dict, log) -> dict:
    ys, ks = steer["yaw_sign"], steer["k_steer"]

    def hold(y0):
        """Heading hold: steer so the curvature cancels the heading error (keeps the run straight)."""
        def f(m):
            d = math.radians(float(m["yaw"])) - y0
            err = ys * math.atan2(math.sin(d), math.cos(d))          # + = turned right
            return float(np.clip(-1.0 * err / ks, -0.3, 0.3))        # curvature -1/m per rad of error
        return f

    table, a_acc, a_brake = [], 0.0, 0.0
    for thr in (0.2, 0.35, 0.5, 0.7, 1.0):
        link.reset_car()
        st = stop(link, 1.2)
        y0 = math.radians(float(st[-1]["yaw"]))
        msgs = drive_for(link, 6.0, throttle=thr, hold_yaw=hold(y0))
        t, v = times(msgs), np.array([float(m["speed"]) for m in msgs])
        v_end = float(v[t > t[-1] - 0.7].mean())
        table.append([thr, v_end])
        line = f"  throttle {thr:.2f}: {v_end:5.2f} m/s after 6 s"
        if thr == 1.0:
            early = t < t[0] + 2.0
            a_acc = float(np.polyfit(t[early], v[early], 1)[0])
            br = drive_for(link, 4.0, 0.0, 0.0, 1.0)
            tb, vb = times(br), np.array([float(m["speed"]) for m in br])
            moving = vb > 0.5
            if moving.sum() > 3:
                a_brake = float(-np.polyfit(tb[moving], vb[moving], 1)[0])
            line += f", acceleration {a_acc:.2f} m/s2, full brake {a_brake:.2f} m/s2"
        log(line)
    speeds = np.maximum.accumulate([v for _, v in table])
    table = [[t, float(v)] for (t, _), v in zip(table, speeds)]

    lat = []
    for thr in (0.3, 0.5, 0.7, 0.9, 1.0):
        link.reset_car()
        stop(link, 1.2)
        msgs = drive_for(link, 5.0, 1.0, thr)
        t = times(msgs)
        m = [x for x, tt in zip(msgs, t) if tt > t[-1] - 2.0]
        v = float(np.mean([float(x["speed"]) for x in m]))
        k = abs(yaw_unwrap(m)[-1] - yaw_unwrap(m)[0]) / max(path_len(m)[-1], 1e-3)
        a = v * v * k
        lat.append({"throttle": thr, "speed": v, "kappa": float(k), "a_lat": float(a), "kappa_ratio": float(k / abs(ks))})
        log(f"  full lock, throttle {thr:.1f}: {v:5.2f} m/s, radius {1 / max(k, 1e-6):5.2f} m "
            f"({100 * k / abs(ks):3.0f} % of the low-speed curvature) -> lateral {a:.2f} m/s2")
    stop(link, 1.0)
    a_lat = max(x["a_lat"] for x in lat)
    out = {"throttle_table": table, "v_top": float(table[-1][1]), "a_acc_max": a_acc,
           "a_brake_max": a_brake if a_brake > 0.5 else 3.0, "a_lat_max": a_lat, "lateral_tests": lat}
    log(f"  -> top speed {out['v_top']:.2f} m/s, grip {a_lat:.2f} m/s2, brake {out['a_brake_max']:.2f} m/s2")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="drive.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    sim_cfg = load_sim_config(cfg["sim_config"])
    link = SimLink(sim_cfg, str(Path(sim_cfg["output"]["dir"]) / "_logs"))
    link.start()
    try:
        link.ensure_scene(sim_cfg["generated_scene"])
        link.configure(sim_cfg["car"], sim_cfg["camera"])
        print("1. camera")
        cam, cam_info = calibrate_camera(link, cfg, sim_cfg["camera"], print)
        link.gen_track(SEED, {"road_width": 10.0})
        print("2. steering")
        steer = calibrate_steering(link, cam_info["yaw_sign"], print)
        print("3. dynamics")
        dyn = calibrate_dynamics(link, steer, print)
        n0 = link.h.seq
        t0 = time.time()
        drive_for(link, 2.0, 0, 0, 1)
        hz = (link.h.seq - n0) / (time.time() - t0)
    except SimSetupError as e:
        raise SystemExit(f"sim setup failed: {e}")
    finally:
        link.shutdown()
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "sim_exe": sim_cfg["sim"].get("exe_path"),
           "camera_config": sim_cfg["camera"], "telemetry_hz": round(hz, 1),
           "camera": cam.to_dict(), "camera_info": cam_info, "steer": steer, "dynamics": dyn}
    Path(cfg["calib_file"]).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"telemetry {hz:.1f} Hz\nwrote {cfg['calib_file']}")


if __name__ == "__main__":
    main()
