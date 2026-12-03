"""Teacher (expert driver): drives the raceline of a generated track with full knowledge of it, perturbs the steering
now and then, and records (image, mask, labels) at the telemetry rate. The labels are what the learned driver learns.

    python -m donkey_seg_drive.teacher --seed 700001 --laps 3 --no-record     # watch it drive, lap times
    python -m donkey_seg_drive.teacher --seed 700001 --laps 3 --no-record --no-perturb
    python -m donkey_seg_drive.teacher --split train                         # record every circuit of the plan
    python -m donkey_seg_drive.teacher --split wander --wander               # SEGMENTATION data: off-road views
    python -m donkey_seg_drive.teacher --seed 512345 --wander --no-record    # watch wander mode

Wander mode (segmentation data only, never DriveNet data): the followed line is the raceline shifted by a random
lateral offset, redrawn every hold_m metres; with probability p_out the car centre goes out_m beyond a road edge
(views of the track from outside: what broke roboracingleague_1). Large steering bursts turn the car across /
away from the track. Reduced speed; reset only when far off; every frame_step-th frame is recorded.

Per telemetry frame (20 Hz):
  pose      position from telemetry (world m); heading from yaw, referenced to the track direction at every
            reset (the car starts on node 0 facing node 1) and checked against the direction of motion
  steering  path tracking on the raceline from the pose predicted after the actuation latency: raceline curvature
            (feedforward, averaged over preview_s) - lateral error / L^2 - 2 heading error / L, with L = lookahead(v)
            (= linearised pure pursuit without its corner cutting) -> steering through the calibrated understeer
            model + yaw-rate integral (control.py)
  speed     target = min of the raceline speed over the next react_s seconds -> throttle feedforward + PI / brake
  perturb   (DART-like) bursts of a constant steering offset (and sometimes a throttle offset) added to the
            EXECUTED command; the labels are always the teacher's clean command, which is what brings the car back
  safety    a burst is cut when the car side gets within perturb.min_margin of the road edge; car centre off the
            road (or stuck) -> reset_car, a new episode starts (sequences never cross a reset)

Recorded per circuit (teacher_data/<split>/<circuit_id>/): images/ (verbatim sim bytes), masks/ (sim mask, {0,1}),
meta.jsonl (one row per frame), raceline.json, track_info.json, summary.json. A meta row has the labels
    label   steering, throttle, brake (teacher, clean), state (road-state class, states.STATES), v_target
    exec    steering, throttle, brake actually sent;  perturb  steering / throttle offsets (0 = none)
plus episode / step (frame index inside the episode: LSTM sequences), telemetry (world units), and teacher
diagnostics (raceline index, lateral error, edge margin, lap).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from donkey_seg_datagen.config import load_config as load_sim_config
from donkey_seg_datagen.io_utils import atomic_write_bytes, atomic_write_json
from donkey_seg_datagen.masks import EXT, decode_seg
from donkey_seg_datagen.simlink import SimDisconnected, SimLink, SimSetupError
from donkey_seg_datagen.tracks import layout_of, look

from .config import load_config
from .control import Controller
from .geometry import load_calib, to_world
from .raceline import Raceline, compute_raceline
from .scoring import LapScore, centreline_distance
from .session import add_circuit_args, load_circuit, overrides_of
from .states import STATE_COLOURS, STATES, RoadStates, road_states
from .track import Track

DROP_KEYS = {"image", "image_seg", "imageb", "msg_type"}


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


# ---------------------------------------------------------------------------- pose
class Heading:
    """World heading theta = atan2(dz, dx) from the telemetry yaw: theta = offset + sign * yaw.

    The yaw's zero and direction are not documented, so: sign starts from the calibration (yaw grows when turning
    right -> theta falls), the offset is set at every reset from the track direction at node 0 (where the sim puts
    the car), and once the car has moved `check_m` the heading is compared with the direction of motion. If the
    other sign fits, it is flipped; if neither fits, the teacher stops (something is wrong with the frames)."""

    def __init__(self, yaw_sign: int, check_m: float = 4.0):
        self.sign = -1.0 if yaw_sign >= 0 else 1.0
        self.offset = 0.0
        self.check_m = check_m
        self.verified = False
        self._ref = None

    def reset(self, theta_track: float, yaw_deg: float, pos) -> None:
        y = math.radians(yaw_deg)
        self.offset = theta_track - self.sign * y
        self._ref = (theta_track, y, np.array(pos, dtype=np.float64))

    def theta(self, yaw_deg: float) -> float:
        return wrap(self.offset + self.sign * math.radians(yaw_deg))

    def check(self, yaw_deg: float, pos) -> str | None:
        """Call every frame until verified; returns a message when something was decided."""
        if self.verified or self._ref is None:
            return None
        th0, y0, p0 = self._ref
        d = np.asarray(pos) - p0
        if np.hypot(*d) < self.check_m:
            return None
        motion = math.atan2(d[1], d[0])
        dy = wrap(math.radians(yaw_deg) - y0)          # yaw is 0..360: wrap the change (it can cross 360 -> 0)
        # mid-heading of the stretch vs its chord direction (exact for a constant-curvature stretch)
        err = {s: abs(wrap(th0 + 0.5 * s * dy - motion)) for s in (self.sign, -self.sign)}
        if err[self.sign] < math.radians(15):
            self.verified = True
            return f"heading check ok (error {math.degrees(err[self.sign]):.1f} deg)"
        if err[-self.sign] < math.radians(15):
            self.sign = -self.sign
            self.offset = th0 - self.sign * y0
            self.verified = True
            return f"heading: yaw sign flipped (error {math.degrees(err[self.sign]):.1f} deg)"
        raise SystemExit(f"heading check failed: direction of motion {math.degrees(motion):.0f} deg, mid-stretch heading "
                         f"from yaw {math.degrees(wrap(th0 + 0.5 * self.sign * dy)):.0f} deg (or "
                         f"{math.degrees(wrap(th0 - 0.5 * self.sign * dy)):.0f} deg with the other sign): stop")


# ---------------------------------------------------------------------------- driver
class Teacher:
    def __init__(self, cfg: dict, calib: dict, track: Track, rl: Raceline, rs: RoadStates, perturb: bool, rng,
                 wander: dict | None = None):
        self.cfg, self.tc = cfg, cfg["teacher"]
        # wander mode (segmentation data): follow the raceline shifted by a random lateral offset, often beyond the
        # road edge, at reduced speed, with large steering bursts that turn the car across / away from the track
        self.wander = wander
        self.pc = dict(self.tc["perturb"], **(wander["burst"] if wander else {}))
        self.track, self.rl, self.rs = track, rl, rs
        self.ctrl = Controller(cfg["control"], calib)
        self.yaw_sign = calib["steer"]["yaw_sign"]
        self.heading = Heading(self.yaw_sign)
        self.perturb_on = perturb
        self.rng = rng
        self.ds = float(np.mean(np.diff(rl.s)))
        self.n = len(rl.s)
        self.half_w = track.width / 2
        self.car_half = cfg["car"]["half_width"]
        self.reset_state()

    def reset_state(self) -> None:
        self.ctrl.reset()
        self.i_rl = None
        self.i_cs = None
        self.prev = None
        self.kappa_cmd = 0.0
        self.k_meas_f = None
        self.burst = None           # (t_end, d_steer, d_throttle)
        self.next_burst = None
        self.w_off = 0.0            # wander: current lateral offset of the followed line (m, + = left)
        self.w_target = 0.0
        self.w_left = 0.0           # wander: metres left before the target is redrawn

    def on_reset(self, msg: dict) -> None:
        """reset_car / gen_track put the car on node 0: the raceline / centreline searches start there (a global
        nearest-point search could snap to a neighbouring segment on close-segment tracks)."""
        self.reset_state()
        p0 = self.track.nodes[0]
        self.i_rl = int(np.argmin(np.sum((self.rl.xy - p0) ** 2, axis=1)))
        self.i_cs = 0
        t = self.track.nodes[1] - self.track.nodes[0]
        self.heading.reset(math.atan2(t[1], t[0]), float(msg["yaw"]), (msg["pos_x"], msg["pos_z"]))

    def nearest_rl(self, p: np.ndarray) -> int:
        if self.i_rl is None:
            idx = np.arange(self.n)
        else:
            idx = (self.i_rl + np.arange(-40, 121)) % self.n
        d = np.sum((self.rl.xy[idx] - p) ** 2, axis=1)
        self.i_rl = int(idx[int(np.argmin(d))])
        return self.i_rl

    def lookahead(self, v: float) -> float:
        l0, l1, lmax = self.tc["lookahead"]
        return float(np.clip(l0 + l1 * v, l0, lmax))

    def _schedule(self, t: float) -> None:
        self.next_burst = t + self.rng.exponential(1.0 / self.pc["rate_hz"])

    def _wander_offset(self, i: int, v: float, dt: float) -> float:
        """Lateral offset (m, + = left of the raceline) to follow now. A target is held for a random distance, then
        redrawn: with probability p_out the car centre goes out_m beyond a road edge, else anywhere on the road.
        The offset moves toward the target by at most `slope` m per m travelled (a smooth, drivable path)."""
        w = self.wander
        self.w_left -= max(v, 0.0) * dt
        if self.w_left <= 0.0:
            side = self.rng.choice((-1.0, 1.0))
            if self.rng.uniform() < w["p_out"]:
                centre = side * (self.half_w + self.rng.uniform(*w["out_m"]))
            else:
                centre = self.rng.uniform(-self.half_w, self.half_w)
            self.w_target = centre - float(self.rl.offset[i])     # drawn around the centreline, applied to the raceline
            self.w_left = self.rng.uniform(*w["hold_m"])
        step = w["slope"] * max(v, 1.0) * dt
        self.w_off += float(np.clip(self.w_target - self.w_off, -step, step))
        return self.w_off

    def step(self, msg: dict) -> dict:
        """World-unit telemetry -> commands + labels + diagnostics."""
        c, pc = self.tc, self.pc
        t, v = float(msg["time"]), float(msg["speed"])
        pos = np.array([float(msg["pos_x"]), float(msg["pos_z"])])
        yaw = float(msg["yaw"])
        if self.prev is None:
            dt, dyaw = 0.05, 0.0
        else:
            dt = float(np.clip(t - self.prev[0], 0.005, 0.25))
            dyaw = self.yaw_sign * wrap(math.radians(yaw - self.prev[1]))
        self.prev = (t, yaw)
        note = self.heading.check(yaw, pos)
        th = self.heading.theta(yaw)

        # pose after the actuation latency (current speed and the MEASURED curvature, yaw rate / speed; + = right
        # turn). Predicting with the teacher's own last command instead made the loop unstable as soon as
        # latency_s over-estimated the true delay by ~25 %.
        d = v * c["latency_s"]
        k_meas = dyaw / (v * dt) if v * dt > 0.02 else None
        if k_meas is not None:
            self.k_meas_f = k_meas if self.k_meas_f is None else 0.5 * self.k_meas_f + 0.5 * k_meas
        th_l = th - (self.k_meas_f if self.k_meas_f is not None else self.kappa_cmd) * d
        p_l = pos + d * np.array([math.cos(0.5 * (th + th_l)), math.sin(0.5 * (th + th_l))])
        i = self.nearest_rl(pos)
        j0 = int(np.argmin(np.sum((self.rl.xy[(i + np.arange(0, 60)) % self.n] - p_l) ** 2, axis=1)))
        i_l = (i + j0) % self.n
        # path tracking (left-positive): kappa = kappa_path - e_lat / L^2 - 2 e_head / L  (critically damped in
        # distance; the linearisation of pure pursuit with lookahead L, plus the path curvature as feedforward,
        # so it does not cut corners the way plain pure pursuit does)
        L = self.lookahead(v)
        k_pre = max(1, int(round(v * c["preview_s"] / self.ds)))
        kappa_path = float(self.rl.kappa[(i_l + np.arange(k_pre + 1)) % self.n].mean())
        path_left = np.array([-math.sin(self.rl.heading[i_l]), math.cos(self.rl.heading[i_l])])
        e_lat = float((p_l - self.rl.xy[i_l]) @ path_left)
        if self.wander:
            e_lat -= self._wander_offset(i_l, v, dt)          # follow the shifted line
        e_head = wrap(th_l - float(self.rl.heading[i_l]))
        kappa_left = kappa_path - e_lat / (L * L) - 2.0 * e_head / L
        kappa_right = -kappa_left
        self.kappa_cmd = kappa_right
        steer = self.ctrl.steering_for(kappa_right, v, dt, k_meas)

        # speed: the slowest raceline speed over the next react_s seconds (from the latency pose)
        k_react = max(1, int(round(max(v, 3.0) * c["react_s"] / self.ds)))
        v_target = float(self.rl.v[(i_l + np.arange(k_react + 1)) % self.n].min()) * c["speed_scale"]
        if self.wander:
            v_target = float(np.clip(v_target * self.wander["speed_scale"], self.wander["v_min"], self.wander["v_max"]))
        thr, brk = self.ctrl.speed(v_target, v, dt)

        # geometry for labels / safety
        lab, self.i_cs = self.rs.label_at(pos[0], pos[1], self.i_cs)
        # distance to THIS segment's centreline (local sample found from the previous one), not to the nearest
        # part of the track: on close-segment tracks those differ
        cd = float(np.hypot(*(pos - self.rs.xy[self.i_cs])))
        margin = self.half_w - cd - self.car_half
        to_rl = pos - self.rl.xy[i]
        rl_left = np.array([-math.sin(self.rl.heading[i]), math.cos(self.rl.heading[i])])
        lat_err = float(to_rl @ rl_left)

        # perturbation of the executed command
        d_s = d_t = 0.0
        if self.perturb_on and v > pc["min_speed"]:
            if self.burst is None and self.next_burst is None:
                self._schedule(t)
            if self.burst is None and t >= self.next_burst and margin >= pc.get("start_margin", -1e9):
                amp = self.rng.uniform(*pc["steer_amp"]) * self.rng.choice((-1.0, 1.0))
                dth = 0.0
                if self.rng.uniform() < pc["throttle_p"]:
                    dth = self.rng.uniform(*pc["throttle_amp"])
                self.burst = (t + self.rng.uniform(*pc["duration_s"]), amp, dth)
            if self.burst is not None:
                if t >= self.burst[0] or margin < pc["min_margin"]:
                    self.burst = None
                    self._schedule(t)
                else:
                    d_s, d_t = self.burst[1], self.burst[2]
        # wander look-away bursts REPLACE the steering (added to it, the teacher's correction cancels the turn)
        ex_s = float(np.clip(d_s if (d_s and pc.get("replace")) else steer + d_s, -1.0, 1.0))
        ex_t, ex_b = thr, brk
        if d_t:
            ex_t = float(np.clip(thr + d_t, 0.0, 1.0))
            ex_b = 0.0 if d_t > 0 else brk
        return {"label": {"steering": round(steer, 5), "throttle": round(thr, 5), "brake": round(brk, 5),
                          "state": lab, "state_name": STATES[lab], "v_target": round(v_target, 3)},
                "exec": {"steering": round(ex_s, 5), "throttle": round(ex_t, 5), "brake": round(ex_b, 5)},
                "perturb": {"steering": round(d_s, 4), "throttle": round(d_t, 4)},
                "teacher": {"rl_index": i, "lat_err": round(lat_err, 3), "centre_dist": round(cd, 3),
                            "edge_margin": round(margin, 3), "heading_deg": round(math.degrees(th), 2),
                            "kappa_cmd": round(kappa_right, 5), "lookahead": round(L, 2),
                            "e_head_deg": round(math.degrees(e_head), 2),
                            "wander_offset": round(self.w_off, 3) if self.wander else None},
                "note": note}


# ---------------------------------------------------------------------------- recording
class CircuitWriter:
    def __init__(self, root: Path, circuit_id: str, ext: str):
        self.dir = root / circuit_id
        self.tmp = root / (circuit_id + ".partial")
        if self.tmp.exists():
            shutil.rmtree(self.tmp)                        # an interrupted circuit is redone from scratch
        (self.tmp / "images").mkdir(parents=True)
        (self.tmp / "masks").mkdir(parents=True)
        self.ext = ext
        self.n = 0
        self.meta = open(self.tmp / "meta.jsonl", "w", encoding="utf-8")

    def save(self, img_bytes: bytes, mask: np.ndarray, row: dict) -> None:
        i = self.n
        row = {"frame": i, "image_file": f"images/{i:06d}.{self.ext}", "mask_file": f"masks/{i:06d}.png", **row}
        (self.tmp / row["image_file"]).write_bytes(img_bytes)          # verbatim sim bytes
        buf = io.BytesIO()
        Image.fromarray(mask, mode="L").save(buf, format="PNG")
        (self.tmp / row["mask_file"]).write_bytes(buf.getvalue())
        self.meta.write(json.dumps(row) + "\n")
        self.n += 1

    def finish(self, extra: dict) -> None:
        self.meta.close()
        for name, obj in extra.items():
            atomic_write_json(self.tmp / name, obj)
        if self.dir.exists():
            shutil.rmtree(self.dir)
        self.tmp.rename(self.dir)

    def abort(self) -> None:
        self.meta.close()


# ---------------------------------------------------------------------------- view
class View:
    def __init__(self, pg, w: int, h: int, scale: int = 4):
        self.pg, self.scale = pg, scale
        self.cw, self.ch = w * scale, h * scale
        self.win = pg.display.set_mode((self.cw + 360, self.ch))
        pg.display.set_caption("donkey-seg teacher")
        self.font = pg.font.SysFont("consolas", 16)
        self.big = pg.font.SysFont("consolas", 24, bold=True)

    def draw(self, rgb: np.ndarray, mask: np.ndarray, show_mask: bool, state: int, lines: list[tuple[str, tuple]]) -> None:
        pg = self.pg
        self.win.fill((25, 25, 25))
        img = rgb.astype(np.float32)
        if show_mask:
            m = mask == 1
            img[m] = 0.65 * img[m] + 0.35 * np.array([0, 255, 0])
        self.win.blit(pg.transform.scale(pg.surfarray.make_surface(img.astype(np.uint8).swapaxes(0, 1)),
                                         (self.cw, self.ch)), (0, 0))
        col = tuple(int(STATE_COLOURS[state][k:k + 2], 16) for k in (1, 3, 5))
        pg.draw.rect(self.win, col, (self.cw + 10, 8, 340, 34))
        self.win.blit(self.big.render(STATES[state], True, (255, 255, 255)), (self.cw + 18, 12))
        for j, (text, c) in enumerate(lines):
            self.win.blit(self.font.render(text, True, c), (self.cw + 12, 52 + 20 * j))
        pg.display.flip()


# ---------------------------------------------------------------------------- one circuit
def drive_circuit(link: SimLink, sim_cfg: dict, cfg: dict, calib: dict, seed: int, overrides: dict, *,
                  laps: int, frames: int, writer_root: Path | None, perturb: bool, view, pg, rng,
                  split: str | None = None, wander: dict | None = None, frame_step: int = 1, log=print) -> dict:
    tc = cfg["teacher"]
    circuit, info = load_circuit(link, sim_cfg, None, seed, overrides)
    track = Track.from_track_info(info)
    try:
        off = Track.from_seed(seed, cfg["trackgen_ref"], overrides=overrides)
        err = float(np.abs(off.to_world(track.nodes[0]).nodes - track.nodes).max()) if off.n == track.n else float("inf")
        if err > 0.05:
            log(f"  WARNING: offline nodes differ from the sim's by {err:.3f} m (using the sim's)")
    except SystemExit:
        pass
    rl = compute_raceline(track, calib, cfg)
    rs = road_states(track, cfg)
    log(f"{circuit}: {info['surface_variant']}, width {track.width:.1f} m, {track.length():.0f} m, "
        f"raceline estimate {rl.lap_time:.2f} s{f', {rl.infeasible} infeasible samples' if rl.infeasible else ''}")
    if writer_root is not None and rl.infeasible > tc["max_infeasible"]:
        # corners tighter than the car's full lock: the teacher would only record reset loops. Marked, so a
        # rerun of --split does not retry it (drop teacher.max_infeasible to change the verdict: delete SKIPPED.json)
        log(f"  {circuit}: SKIPPED, {rl.infeasible} raceline samples tighter than full lock "
            f"(> teacher.max_infeasible {tc['max_infeasible']})")
        atomic_write_json(writer_root / circuit / "SKIPPED.json", {
            "reason": "infeasible", "infeasible": rl.infeasible, "min_radius_m": round(1.0 / max(float(np.abs(
                rl.kappa).max()), 1e-6), 2), "width": track.width, "overrides": overrides, "layout": layout_of(info),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        return {"circuit": circuit, "stopped": "infeasible", "frames": 0}
    teacher = Teacher(cfg, calib, track, rl, rs, perturb or wander is not None, rng, wander)
    off_road_m = (wander["out_m"][1] + wander["reset_extra_m"]) if wander else tc["off_road_m"]
    n_seen = 0
    score = LapScore(track.width, cfg["car"]["half_width"], info["length"], info["nodes"])
    ext = EXT[str(sim_cfg["camera"]["img_enc"]).upper()]
    writer = CircuitWriter(writer_root, circuit, ext) if writer_root is not None else None
    discard_s = float(sim_cfg["sim"]["discard_s"])
    discard_until = time.time() + discard_s
    episode, step_i, resets, slow_since = 0, 0, 0, None
    need_ref, paused, show_mask, stop = True, False, True, None
    n_frames = n_pert = 0
    counts = np.zeros(len(STATES), dtype=np.int64)
    try:
        while stop is None:
            if view:
                for e in pg.event.get():
                    if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                        stop = "quit"
                    elif e.type == pg.KEYDOWN and e.key == pg.K_SPACE:
                        paused = not paused
                    elif e.type == pg.KEYDOWN and e.key == pg.K_m:
                        show_mask = not show_mask
                    elif e.type == pg.KEYDOWN and e.key == pg.K_n:
                        stop = "skipped"
            seq, raw = link.next_frame()
            msg = to_world(raw)
            now = time.time()
            if now < discard_until or paused:
                link.control(0.0, 0.0, 1.0)
                need_ref = True
                continue
            if need_ref:
                teacher.on_reset(msg)
                need_ref = False
            out = teacher.step(msg)
            if out["note"]:
                log(f"  {out['note']}")
            ex = out["exec"]
            link.control(ex["steering"], ex["throttle"], ex["brake"])
            lap = score.update(msg)
            if lap:
                log(f"  lap {lap['lap']}: {lap['time_s']:.2f} s{' (standing start)' if lap['standing_start'] else ''} "
                    f"(estimate {rl.lap_time:.2f}), mean {lap['mean_speed']:.1f} m/s, min edge margin "
                    f"{lap['min_margin_m']} m, wheel over edge {lap['edge_frames']}, off road {lap['off_track_frames']}")
            mask = decode_seg(raw["image_seg"])
            n_seen += 1
            record = (n_seen - 1) % frame_step == 0
            if writer is not None and record:
                tel = {k: v for k, v in msg.items() if k not in DROP_KEYS}
                row = {"split": split, "circuit_id": circuit, "seed": seed, "track": look(info),
                       "track_layout": layout_of(info),
                       "episode": episode, "step": step_i, "telemetry_seq": seq, "sim_time": msg.get("time"),
                       "wall_time": now, "label": out["label"], "exec": out["exec"], "perturb": out["perturb"],
                       "teacher": {**out["teacher"], "lap": len(score.laps)}, "telemetry": tel,
                       "mode": "wander" if wander else "drive"}
                writer.save(base64.b64decode(raw["image"]), mask, row)
            n_frames += record
            step_i += 1
            n_pert += out["perturb"]["steering"] != 0.0
            counts[out["label"]["state"]] += 1
            # reset rules: centre off the road, or stuck
            off_road = out["teacher"]["centre_dist"] > track.width / 2 + off_road_m
            v = float(msg["speed"])
            slow_since = (slow_since or now) if v < 1.0 else None
            if off_road or (slow_since and now - slow_since > tc["stuck_s"]):
                log(f"  {'off the road' if off_road else 'stuck'} -> reset_car (episode {episode + 1})")
                link.reset_car()
                score.car_reset()
                resets += 1
                episode += 1
                step_i = 0
                slow_since = None
                discard_until = time.time() + discard_s
                need_ref = True
            if laps and len(score.laps) >= laps:
                stop = "laps done"
            if frames and n_frames >= frames:
                stop = "frames done"
            if view:
                rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(raw["image"]))).convert("RGB"))
                lb, tt = out["label"], out["teacher"]
                best = min((l["time_s"] for l in score.laps), default=None)
                view.draw(rgb, mask, show_mask, lb["state"], [
                    (f"circuit  {circuit}", (230, 230, 230)),
                    (f"look     {info['surface_variant']}, w {track.width:.1f} m", (160, 160, 160)),
                    ("", (0, 0, 0)),
                    (f"speed    {v:5.1f} m/s  target {lb['v_target']:5.1f}", (230, 230, 230)),
                    (f"steer    {lb['steering']:+.2f}  exec {ex['steering']:+.2f}", (230, 230, 230)),
                    (f"thr/brk  {lb['throttle']:.2f}/{lb['brake']:.2f}  exec {ex['throttle']:.2f}/{ex['brake']:.2f}",
                     (230, 230, 230)),
                    (f"PERTURB  {out['perturb']['steering']:+.2f}" if out["perturb"]["steering"] else "",
                     (255, 140, 60)),
                    (f"lat err  {tt['lat_err']:+.2f} m  margin {tt['edge_margin']:+.2f} m",
                     (230, 230, 230) if tt["edge_margin"] > 0 else (255, 90, 90)),
                    ("", (0, 0, 0)),
                    (f"laps     {len(score.laps)}   best {best:.2f} s" if best else f"laps     {len(score.laps)}",
                     (120, 230, 120)),
                    (f"estimate {rl.lap_time:.2f} s", (160, 160, 160)),
                    (f"frames   {n_frames}{'' if writer else ' (not recorded)'}  episode {episode}", (160, 160, 160)),
                    (f"resets   {resets}", (230, 230, 230) if not resets else (255, 160, 80)),
                    ("", (0, 0, 0)),
                    ("PAUSED" if paused else "", (255, 120, 120)),
                    ("ESC quit  SPACE pause  M mask  N skip", (140, 140, 140)),
                ])
    except BaseException:
        if writer is not None:
            writer.abort()
        raise
    finally:
        try:
            link.control(0.0, 0.0, 1.0)
        except Exception:
            pass
    summary = {"circuit": circuit, "seed": seed, "overrides": overrides, "stopped": stop, "frames": n_frames,
               "episodes": episode + 1, "resets": resets, "perturbed_frames": int(n_pert),
               "state_counts": {STATES[k]: int(counts[k]) for k in range(len(STATES))},
               "laps": score.laps, "raceline_lap_estimate": round(rl.lap_time, 3),
               "raceline_params": rl.params, "teacher_config": cfg["teacher"], "perturb": perturb,
               "mode": "wander" if wander else "drive", "wander": wander, "frame_step": frame_step,
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if writer is not None:
        if stop in ("frames done", "laps done"):
            writer.finish({"summary.json": summary, "track_info.json": info, "raceline.json": rl.to_dict(),
                           "states.json": {"states": list(STATES), "s": rs.s.round(3).tolist(),
                                           "label": rs.label.tolist(), "params": rs.params}})
        else:
            writer.abort()
            log(f"  {circuit} not complete ({stop}): its partial data is discarded")
    with open(cfg["results_file"], "a", encoding="utf-8") as f:
        f.write(json.dumps({k: summary[k] for k in ("time", "circuit", "stopped", "frames", "resets", "laps",
                                                    "raceline_lap_estimate", "perturb")} | {"driver": "teacher"}) + "\n")
    best = min((l["time_s"] for l in score.laps if not l["standing_start"]), default=None)
    log(f"  {circuit}: {stop}, {n_frames} frames, {resets} resets, best flying lap "
        f"{f'{best:.2f} s' if best else '-'} (estimate {rl.lap_time:.2f} s)")
    return summary


# ---------------------------------------------------------------------------- CLI
def plan_todo(cfg: dict, sim_cfg: dict, split: str) -> list[dict]:
    """Generated circuits of the split's plan.json (drawn and saved now if the split has none yet, exactly as
    the manual collector would), minus teacher.exclude_seeds."""
    from donkey_seg_datagen.plan import load_or_create_plan
    if split not in sim_cfg["splits"] and not (Path(sim_cfg["output"]["dir"]) / split / "plan.json").exists():
        raise SystemExit(f"split '{split}' is neither in data_generation_config.yaml nor has a plan.json")
    plan = load_or_create_plan(sim_cfg, split)
    if plan.get("kind") != "generated":
        raise SystemExit(f"split '{split}' is not a generated split (the teacher needs gen_track seeds)")
    excl = set(int(s) for s in cfg["teacher"]["exclude_seeds"])
    return [c for c in plan["circuits"] if c.get("seed") is not None and int(c["seed"]) not in excl]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="drive.yaml")
    ap.add_argument("--split", help="record every generated circuit of <output.dir>/<split>/plan.json (minus "
                                    "teacher.exclude_seeds) into <teacher.out_dir>/<split>/")
    add_circuit_args(ap, required=False, scenes=False)      # generated tracks only (the raceline needs the nodes)
    ap.add_argument("--laps", type=int, default=0, help="stop after N laps (single track; 0 = until ESC)")
    ap.add_argument("--frames", type=int, help="frames per circuit (default teacher.frames_per_circuit with --split)")
    ap.add_argument("--no-record", action="store_true", help="drive only (single track)")
    ap.add_argument("--no-perturb", action="store_true")
    ap.add_argument("--wander", action="store_true",
                    help="segmentation-data mode (teacher.wander): random offsets beyond the road, look-away bursts, "
                         "reduced speed; with --split: frames / frame_step from the plan. NOT driving data")
    ap.add_argument("--no-view", action="store_true")
    ap.add_argument("--rng-seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.split and args.seed is not None:
        ap.error("--split and --seed are exclusive")
    if not args.split and not args.no_record and not (args.laps or args.frames):
        ap.error("recording a single track needs --laps or --frames (or use --no-record)")
    cfg = load_config(args.config)
    calib = load_calib(cfg["calib_file"])
    sim_cfg = load_sim_config(cfg["sim_config"])
    out_root = Path(cfg["teacher"]["out_dir"])
    wander = cfg["teacher"]["wander"] if args.wander else None
    mode = "wander" if wander else "drive"
    if args.split:
        plan = plan_todo(cfg, sim_cfg, args.split)
        root = out_root / args.split
        if (root / "manifest.json").exists():
            prev = json.loads((root / "manifest.json").read_text(encoding="utf-8")).get("mode", "drive")
            if prev != mode:
                raise SystemExit(f"{root} holds {prev}-mode recordings; this run is {mode} mode (use another split)")
        done = {p.name for p in root.iterdir() if p.is_dir() and ((p / "summary.json").exists()
                                                                  or (p / "SKIPPED.json").exists())} if root.exists() else set()
        todo = []
        for c in plan:
            if f"gen_s{c['seed']}" in done:
                continue
            f_ = args.frames or int(c["frames"])          # the plan's frames per circuit (both modes)
            todo.append((int(c["seed"]), dict(c.get("overrides") or {}), f_, int(c["frame_step"]) if wander else 1))
        print(f"split {args.split} ({mode} mode): {len(done)} circuits done, {len(todo)} to record -> {root}")
        if not todo:
            return
        root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(root / "manifest.json", {"split": args.split, "mode": mode, "config": cfg,
                                                   "calib_created": calib.get("created"),
                                                   "exclude_seeds": cfg["teacher"]["exclude_seeds"],
                                                   "sim_exe": sim_cfg["sim"].get("exe_path")})
    else:
        if args.seed is None:
            ap.error("give --seed (single track) or --split")
        todo = [(args.seed, overrides_of(args), args.frames or 0, int(wander["frame_step"]) if wander else 1)]
        root = None if args.no_record else out_root / ("single_wander" if wander else "single")
    link = SimLink(sim_cfg, str(Path(sim_cfg["output"]["dir"]) / "_logs"))
    pg = view = None
    rng = np.random.default_rng(args.rng_seed)
    try:
        link.start()
        if not args.no_view:
            import pygame as pg
            pg.init()
            view = View(pg, int(sim_cfg["camera"]["img_w"]), int(sim_cfg["camera"]["img_h"]))
        for k, (seed, ov, frames, fstep) in enumerate(todo):
            if args.split:
                print(f"[{k + 1}/{len(todo)}]", end=" ")
            res = drive_circuit(link, sim_cfg, cfg, calib, seed, ov, laps=0 if args.split else args.laps,
                                frames=frames, writer_root=root, perturb=not args.no_perturb, view=view, pg=pg,
                                rng=rng, split=args.split, wander=wander, frame_step=fstep)
            if res["stopped"] == "quit":
                break
    except SimSetupError as e:
        raise SystemExit(f"sim setup failed: {e}")
    except SimDisconnected as e:
        raise SystemExit(f"lost the sim: {e}")
    finally:
        try:
            link.send({"msg_type": "seg_config", "enabled": "0"})
        except Exception:
            pass
        link.shutdown()
        if pg:
            pg.quit()


if __name__ == "__main__":
    main()
