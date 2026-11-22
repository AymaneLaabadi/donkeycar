"""Autonomous driving from the road mask.

    python -m donkey_seg_drive.drive --seed 700001 --laps 2                     # sim's own mask
    python -m donkey_seg_drive.drive --seed 700001 --noise 0.5                  # + synthetic segmentation errors
    python -m donkey_seg_drive.drive --scene warren --mask model --run runs/<run>
    python -m donkey_seg_drive.drive --seed 700001 --surface carpet --no-view --laps 3

Per frame: mask (sim image_seg, or the trained model's prediction) -> cleanup -> BEV -> smoothed
corridor -> min-curvature path + speed profile -> pure pursuit + speed control. Driving inputs: the
mask, speed and yaw (wheel odometry + IMU on a real car). cte / hit are read ONLY to score laps.

Window: camera with the cleaned mask | bird's-eye view (white road, dark blue unseen, yellow corridor bounds,
path coloured by planned speed, red = pure-pursuit target) | panel.
Keys: ESC quit, R reset car, SPACE pause, UP/DOWN aggression +-0.05, M mask overlay on/off.
Each finished lap is appended to drive_results.jsonl.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from donkey_seg_datagen.config import load_config as load_sim_config
from donkey_seg_datagen.masks import decode_seg
from donkey_seg_datagen.simlink import SimDisconnected, SimLink, SimSetupError
from donkey_seg_datagen.tracks import CENTRE_MODES, COLOURS, OUTDOOR_GROUNDS, SURFACE_VARIANTS, SURFACES

from .config import load_config
from .control import Controller
from .geometry import BevGrid, CameraModel, load_calib, to_world
from .perception import clean_mask, corrupt, trace_corridor
from .planner import Planner


class Driver:
    """mask + telemetry -> (steering, throttle, brake); keeps the state of planner and controller."""

    def __init__(self, cfg: dict, calib: dict):
        self.cfg, self.calib = cfg, calib
        p = cfg["perception"]
        self.cam = CameraModel(**calib["camera"])
        self.grid = BevGrid(self.cam, p["bev_res"], p["bev_x"], tuple(p["bev_z"]), p["max_range"])
        self.planner = Planner(cfg["planner"], calib["dynamics"], calib["steer"])
        self.ctrl = Controller(cfg["control"], calib)
        self.yaw_sign = calib["steer"]["yaw_sign"]
        self.prev = None
        self.lost_s = 0.0
        self.ms = 0.0
        self.debug: dict = {}

    def reset(self) -> None:
        self.ctrl.reset()
        self.planner.prev_a = None
        self.prev, self.lost_s = None, 0.0

    def step(self, prob: np.ndarray, msg: dict, paused: bool = False) -> tuple[float, float, float]:
        t0 = time.perf_counter()
        p, c = self.cfg["perception"], self.cfg["control"]
        t, v, yaw = float(msg.get("time", 0.0)), float(msg.get("speed", 0.0)), math.radians(float(msg.get("yaw", 0.0)))
        if self.prev is None:
            dt, dyaw = 0.05, 0.0
        else:
            dt = float(np.clip(t - self.prev[0], 0.005, 0.25))
            d = yaw - self.prev[1]
            dyaw = self.yaw_sign * math.atan2(math.sin(d), math.cos(d))
        self.prev = (t, yaw)
        clean = clean_mask(prob, p["threshold"], p["open_px"], p["close_px"])
        bev = self.grid.project(clean.astype(np.float32))
        cor = trace_corridor(bev, self.grid, p)
        plan = self.planner.plan(cor, v)
        if len(plan.path) < 2:
            self.lost_s += dt
        else:
            self.lost_s = 0.0
        v_target = plan.v_target
        recovering = not plan.ok                             # corridor too short / lost: steer to the road pixels
        if self.lost_s > 0:
            road_px = clean[clean.shape[0] // 2:].sum()
            v_target = self.cfg["planner"]["v_crawl"] if (self.lost_s < c["lost_timeout_s"] or road_px > 20) else 0.0
        if paused:
            v_target = 0.0
        k_meas = dyaw / (v * dt) if v * dt > 0.02 else None   # measured curvature (IMU yaw rate / speed)
        steer = self.ctrl.recovery_steering(clean, dt) if recovering else self.ctrl.steering(plan, v, dt, k_meas)
        thr, brk = self.ctrl.speed(v_target, v, dt)
        if v_target == 0.0:
            thr, brk = 0.0, 1.0
        self.ms = 1000 * (time.perf_counter() - t0)
        self.debug = {"clean": clean, "bev": bev, "cor": cor, "plan": plan, "v_target": v_target, "v": v}
        return steer, thr, brk


# ---------------------------------------------------------------------------- lap scoring (ground truth)
def centreline_distance(nodes: np.ndarray, x: float, z: float) -> float:
    """Distance (m) from a point to the closed polyline through the track nodes."""
    a = nodes
    ab = np.roll(nodes, -1, axis=0) - a
    p = np.array([x, z])
    u = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0.0, 1.0)
    return float(np.min(np.linalg.norm(a + u[:, None] * ab - p, axis=1)))


class LapScore:
    """Laps from activeNode wrap-around, accepted only if the car really went round (distance driven >= 70 %
    of the track length, or node progress >= 60 % on scenes). A reset restarts the lap (it counts against it).

    Safety (generated tracks): the exact distance of the car to the track centreline (gen_track return_nodes,
    world units like pos_*) gives the margin between the car's side and the road edge every frame:
        margin = road_width / 2 - distance - car_half_width
    margin < 0: a wheel is over the outer edge line; distance > road_width / 2: the car centre is off the road.
    Scoring only: the driver never sees this."""

    def __init__(self, road_width: float | None, car_half: float, length: float | None = None,
                 nodes: list | None = None):
        self.half = None if road_width is None else road_width / 2
        self.car_half = car_half
        self.length = length
        self.nodes = None if not nodes else np.asarray(nodes, dtype=np.float64)
        self.laps: list[dict] = []
        self.prev_node, self.prev_t, self.t_start = None, None, None
        self.resets_total = 0
        self.reset_lap()

    def reset_lap(self) -> None:
        self.cur = {"frames": 0, "off_frames": 0, "edge_frames": 0, "hits": 0, "max_cte": 0.0, "v_sum": 0.0,
                    "resets": 0, "progress": 0.0, "dist": 0.0, "min_margin": float("inf"), "max_speed": 0.0}

    def car_reset(self) -> None:
        """reset_car puts the car back on node 0: the running lap is void, timing restarts."""
        self.resets_total += 1
        resets = self.cur["resets"] + 1
        self.reset_lap()
        self.cur["resets"] = resets
        self.prev_node, self.t_start = None, None

    def update(self, msg: dict) -> dict | None:
        t, node, total = float(msg["time"]), int(msg.get("activeNode", 0)), int(msg.get("totalNodes", 0) or 1)
        v, cte = float(msg.get("speed", 0.0)), abs(float(msg.get("cte", 0.0)))
        c = self.cur
        c["frames"] += 1
        if self.prev_t is not None:
            c["dist"] += v * max(0.0, min(t - self.prev_t, 0.25))
        self.prev_t = t
        if node < 0.9 * total:
            c["progress"] = max(c["progress"], node / total)
        c["v_sum"] += v
        c["max_cte"] = max(c["max_cte"], cte)
        if msg.get("hit", "none") not in ("none", None, ""):
            c["hits"] += 1
        c["max_speed"] = max(c["max_speed"], v)
        if self.half is not None and self.nodes is not None:
            d = centreline_distance(self.nodes, float(msg["pos_x"]), float(msg["pos_z"]))
            margin = self.half - d - self.car_half
            c["min_margin"] = min(c["min_margin"], margin)
            c["off_frames"] += d > self.half                      # car centre outside the road
            c["edge_frames"] += margin < 0                        # a wheel over the outer edge line
        if self.t_start is None:
            self.t_start = t
        done = None
        wrapped = self.prev_node is not None and self.prev_node > 0.7 * total and node < 0.3 * total
        went_round = c["dist"] >= 0.7 * self.length if self.length else c["progress"] >= 0.6
        if wrapped and went_round:
            done = {"lap": len(self.laps) + 1, "time_s": round(t - self.t_start, 3),
                    "standing_start": not self.laps or self.laps[-1].get("void", False) or c["resets"] > 0,
                    "distance_m": round(c["dist"], 1), "mean_speed": round(c["v_sum"] / max(c["frames"], 1), 3),
                    "max_speed": round(c["max_speed"], 2), "max_cte": round(c["max_cte"], 3),
                    "min_margin_m": None if c["min_margin"] == float("inf") else round(c["min_margin"], 3),
                    "off_track_frames": c["off_frames"],
                    "edge_frames": c["edge_frames"], "hits": c["hits"], "resets": c["resets"], "frames": c["frames"]}
            self.laps.append(done)
            self.t_start = t
            self.reset_lap()
        self.prev_node = node
        return done


# ---------------------------------------------------------------------------- view
class View:
    def __init__(self, pg, cam_w: int, cam_h: int, grid: BevGrid, scale: int = 3):
        self.pg, self.scale, self.grid = pg, scale, grid
        self.cw, self.ch = cam_w * scale, cam_h * scale
        self.bh = self.ch
        self.bw = int(self.bh * grid.nx / grid.nz)
        self.win = pg.display.set_mode((self.cw + self.bw + 330, self.ch + 24))
        pg.display.set_caption("donkey-seg drive")
        self.font = pg.font.SysFont("consolas", 16)

    def bev_px(self, x, z):
        cx, cz = self.grid.to_cell(np.asarray(x), np.asarray(z))
        return self.cw + cx * self.bw / self.grid.nx, 24 + self.bh - cz * self.bh / self.grid.nz

    def draw(self, rgb: np.ndarray, d: dict, lines: list[tuple[str, tuple]], show_mask: bool) -> None:
        pg = self.pg
        self.win.fill((25, 25, 25))
        img = rgb.astype(np.float32)
        if show_mask:
            m = d["clean"]
            img[m] = 0.6 * img[m] + 0.4 * np.array([0, 255, 0])
        self.win.blit(pg.transform.scale(pg.surfarray.make_surface(img.astype(np.uint8).swapaxes(0, 1)),
                                         (self.cw, self.ch)), (0, 24))
        bev = d["bev"]
        vis = np.zeros(bev.shape + (3,), np.uint8)
        vis[np.isnan(bev)] = (20, 30, 70)
        known = ~np.isnan(bev)
        g = (np.nan_to_num(bev) * 200 + 30).astype(np.uint8)
        vis[known] = np.stack([g, g, g], -1)[known]
        surf = pg.surfarray.make_surface(vis[::-1].swapaxes(0, 1))
        self.win.blit(pg.transform.scale(surf, (self.bw, self.bh)), (self.cw, 24))
        cor, plan = d["cor"], d["plan"]
        if cor.n:
            for side, col in ((cor.lo, (255, 220, 0)), (cor.hi, (255, 220, 0))):
                pts = cor.base + side[:, None] * cor.normal
                xs, ys = self.bev_px(pts[:, 0], pts[:, 1])
                if len(xs) > 1:
                    pg.draw.lines(self.win, col, False, list(zip(xs, ys)), 2)
        if len(plan.path) > 1:
            xs, ys = self.bev_px(plan.path[:, 0], plan.path[:, 1])
            vmax = max(float(plan.v.max()), 1e-3)
            for i in range(len(xs) - 1):
                f = float(plan.v[i]) / vmax
                pg.draw.line(self.win, (int(255 * (1 - f)), int(255 * f), 60), (xs[i], ys[i]), (xs[i + 1], ys[i + 1]), 3)
        tp = d.get("target")
        if tp is not None:
            x, y = self.bev_px(tp[0], tp[1])
            pg.draw.circle(self.win, (255, 40, 40), (int(x), int(y)), 5)
        x, y = self.bev_px(0.0, 0.0)
        pg.draw.rect(self.win, (80, 160, 255), (int(x) - 4, int(y) - 6, 8, 12))
        self.win.blit(self.font.render("camera + cleaned mask", True, (150, 150, 150)), (6, 4))
        self.win.blit(self.font.render("bird's-eye view", True, (150, 150, 150)), (self.cw + 6, 4))
        for j, (text, col) in enumerate(lines):
            self.win.blit(self.font.render(text, True, col), (self.cw + self.bw + 12, 8 + 20 * j))
        pg.display.flip()


# ---------------------------------------------------------------------------- session
def load_circuit(link: SimLink, sim_cfg: dict, scene, seed, overrides) -> tuple[str, dict | None]:
    if seed is not None:
        link.ensure_scene(sim_cfg["generated_scene"])
        link.configure(sim_cfg["car"], sim_cfg["camera"])
        info = link.gen_track(seed, {**overrides, "return_nodes": "1"})   # centreline: lap scoring only
        return f"gen_s{seed}", info
    link.ensure_scene(scene)
    link.configure(sim_cfg["car"], sim_cfg["camera"])
    return scene, None


def run(args, cfg: dict, link: SimLink | None = None, log=print) -> dict:
    """Drive one circuit; returns {"circuit", "laps": [...], ...}. Reuses `link` if given (tune.py)."""
    calib = load_calib(cfg["calib_file"])
    sim_cfg = load_sim_config(cfg["sim_config"])
    cam_now = {k: sim_cfg["camera"][k] for k in ("img_w", "img_h", "fov", "rot_x", "offset_y")}
    cam_cal = {k: calib["camera_config"][k] for k in cam_now}
    if cam_now != cam_cal:
        raise SystemExit(f"camera config changed since calibration ({cam_cal} -> {cam_now}): rerun calibrate")
    if args.aggression is not None:
        cfg["planner"]["aggression"] = args.aggression
    driver = Driver(cfg, calib)
    seg = None
    if args.mask == "model":
        from donkey_seg_train.live import Segmenter
        seg = Segmenter(Path(args.run), args.checkpoint)
    rng = np.random.default_rng(args.noise_seed)
    own_link = link is None
    if own_link:
        link = SimLink(sim_cfg, str(Path(sim_cfg["output"]["dir"]) / "_logs"))
        link.start()
    pg = view = None
    if not args.no_view:
        import pygame as pg
        pg.init()
        view = View(pg, int(sim_cfg["camera"]["img_w"]), int(sim_cfg["camera"]["img_h"]), driver.grid)
    circuit, info = load_circuit(link, sim_cfg, args.scene, args.seed, args.overrides)
    score = LapScore(info["road_width"] if info else None, cfg["planner"]["car_half_width"],
                     info["length"] if info else None, info.get("nodes") if info else None)
    look = (f"{info['surface_variant']}, width {info['road_width']:.1f} m, {info['corners']} corners, "
            f"{info['length']:.0f} m" if info else args.scene)
    log(f"driving {circuit} ({look}) | mask {args.mask}{f' + noise {args.noise}' if args.noise else ''} | "
        f"aggression {driver.planner.aggression:.2f}")
    discard_until = time.time() + float(sim_cfg["sim"]["discard_s"])
    paused, show_mask, slow_since, t_wall0 = False, True, None, time.time()
    frames, ms_sum = 0, 0.0
    try:
        while True:
            if view:
                for e in pg.event.get():
                    if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                        return finish(cfg, args, circuit, info, score, driver, frames, ms_sum, log, "quit")
                    if e.type == pg.KEYDOWN:
                        if e.key == pg.K_r:
                            link.reset_car()
                            driver.reset()
                            score.car_reset()
                            discard_until = time.time() + float(sim_cfg["sim"]["discard_s"])
                        elif e.key == pg.K_SPACE:
                            paused = not paused
                        elif e.key == pg.K_m:
                            show_mask = not show_mask
                        elif e.key in (pg.K_UP, pg.K_DOWN):
                            driver.planner.set_aggression(driver.planner.aggression + (0.05 if e.key == pg.K_UP else -0.05))
            _, raw = link.next_frame()
            msg = to_world(raw)                         # speed / pos in world metres (sim sends them / 8)
            if time.time() < discard_until:
                link.control(0.0, 0.0, 1.0)
                continue
            rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(msg["image"]))).convert("RGB"))
            if seg is not None:
                prob = seg(rgb)
            else:
                prob = corrupt(decode_seg(msg["image_seg"]), rng, args.noise) if args.noise else \
                    decode_seg(msg["image_seg"]).astype(np.float32)
            steer, thr, brk = driver.step(prob, msg, paused)
            link.control(steer, thr, brk)
            frames += 1
            ms_sum += driver.ms
            lap = score.update(msg)
            if lap:
                lap.update({"circuit": circuit, "mask": args.mask, "noise": args.noise,
                            "aggression": round(driver.planner.aggression, 3)})
                log(f"  lap {lap['lap']}: {lap['time_s']:.2f} s{' (standing start)' if lap['standing_start'] else ''}, "
                    f"mean {lap['mean_speed']:.1f} m/s, max {lap['max_speed']:.1f} m/s, min edge margin "
                    f"{lap['min_margin_m']} m, wheel over edge {lap['edge_frames']} frames, centre off road "
                    f"{lap['off_track_frames']}, hits {lap['hits']}")
                if args.laps and len(score.laps) >= args.laps:
                    return finish(cfg, args, circuit, info, score, driver, frames, ms_sum, log, "laps done")
            # stuck (crashed into something / lost): reset like a safety driver would
            if float(msg.get("speed", 0)) < 1.0 and not paused:
                slow_since = slow_since or time.time()
                if time.time() - slow_since > 5.0:
                    log("  stuck for 5 s -> reset_car")
                    link.reset_car()
                    driver.reset()
                    score.car_reset()
                    slow_since = None
                    discard_until = time.time() + float(sim_cfg["sim"]["discard_s"])
            else:
                slow_since = None
            if args.max_time and time.time() - t_wall0 > args.max_time:
                return finish(cfg, args, circuit, info, score, driver, frames, ms_sum, log, "time limit")
            if view:
                d = dict(driver.debug, target=driver.ctrl.target_pt)
                pl = d["plan"]
                last = score.laps[-1] if score.laps else None
                view.draw(rgb, d, [
                    (f"circuit  {circuit}", (230, 230, 230)),
                    (f"mask     {args.mask}{' +noise' if args.noise else ''}", (160, 160, 160)),
                    ("", (0, 0, 0)),
                    (f"speed    {d['v']:5.2f} m/s", (230, 230, 230)),
                    (f"target   {d['v_target']:5.2f} m/s", (120, 230, 120)),
                    (f"steer    {steer:+.2f}  thr {thr:.2f} brk {brk:.2f}", (230, 230, 230)),
                    (f"corridor {d['cor'].length:5.1f} m {pl.note}", (230, 230, 230) if pl.ok else (255, 160, 80)),
                    (f"aggress. {driver.planner.aggression:.2f}", (255, 210, 90)),
                    (f"step     {driver.ms:5.1f} ms", (160, 160, 160)),
                    ("", (0, 0, 0)),
                    (f"laps     {len(score.laps)}", (230, 230, 230)),
                    (f"last     {last['time_s']:.2f} s" if last else "last     -", (230, 230, 230)),
                    (f"best     {min(l['time_s'] for l in score.laps):.2f} s" if score.laps else "best     -", (120, 230, 120)),
                    ("", (0, 0, 0)),
                    ("PAUSED" if paused else "", (255, 120, 120)),
                    ("ESC quit  R reset  SPACE pause", (140, 140, 140)),
                    ("UP/DOWN aggression  M mask", (140, 140, 140)),
                ], show_mask)
    finally:
        try:
            link.control(0.0, 0.0, 1.0)
        except Exception:
            pass
        if own_link:
            try:
                link.send({"msg_type": "seg_config", "enabled": "0"})
            except Exception:
                pass
            link.shutdown()
        if pg:
            pg.quit()


def finish(cfg, args, circuit, info, score, driver, frames, ms_sum, log, why) -> dict:
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "circuit": circuit, "track": info and {
        k: info.get(k) for k in ("surface_variant", "road_width", "corners", "length", "min_radius")},
        "mask": args.mask, "run": str(args.run) if args.mask == "model" else None, "noise": args.noise,
        "aggression": round(driver.planner.aggression, 3), "laps": score.laps, "stopped": why,
        "resets_open": score.cur["resets"], "resets_total": score.resets_total, "progress_open": round(score.cur["progress"], 3),
        "step_ms": round(ms_sum / max(frames, 1), 2)}
    if score.laps:
        with open(cfg["results_file"], "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
    log(f"{why}: {len(score.laps)} laps, mean step {res['step_ms']} ms")
    return res


def add_circuit_args(ap: argparse.ArgumentParser) -> None:
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--seed", type=int, help="generated track (gen_track)")
    where.add_argument("--scene", help="existing scene, e.g. warren")
    look = ap.add_argument_group("gen_track look overrides (with --seed)")
    look.add_argument("--surface", choices=SURFACES)
    look.add_argument("--surface-variant", choices=[v for vs in SURFACE_VARIANTS.values() for v in vs])
    look.add_argument("--edge-color", choices=COLOURS)
    look.add_argument("--centre-mode", choices=CENTRE_MODES)
    look.add_argument("--centre-color", choices=COLOURS)
    look.add_argument("--ground", choices=OUTDOOR_GROUNDS + ("carpet",))
    look.add_argument("--road-width", type=float)


def overrides_of(args) -> dict:
    keys = ("surface", "surface_variant", "edge_color", "centre_mode", "centre_color", "ground", "road_width")
    return {k: getattr(args, k) for k in keys if getattr(args, k, None) is not None}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="drive.yaml")
    add_circuit_args(ap)
    ap.add_argument("--mask", choices=["sim", "model"], default="sim", help="sim = the sim's image_seg; model = --run")
    ap.add_argument("--run", help="trained run folder (with --mask model)")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--noise", type=float, default=0.0, help="synthetic segmentation errors on the sim mask, 0..1")
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--laps", type=int, default=0, help="stop after N laps (0 = until ESC)")
    ap.add_argument("--max-time", type=float, default=0, help="wall-clock limit, s")
    ap.add_argument("--aggression", type=float, help="override planner.aggression (0..1]")
    ap.add_argument("--no-view", action="store_true")
    args = ap.parse_args(argv)
    args.overrides = overrides_of(args)
    if args.mask == "model" and not args.run:
        ap.error("--mask model needs --run runs/<run>")
    if args.overrides and args.seed is None:
        ap.error("look overrides need --seed")
    if args.no_view and not (args.laps or args.max_time):
        ap.error("--no-view needs --laps or --max-time")
    cfg = load_config(args.config)
    try:
        run(args, cfg)
    except SimSetupError as e:
        raise SystemExit(f"sim setup failed: {e}")
    except SimDisconnected as e:
        raise SystemExit(f"lost the sim: {e}")


if __name__ == "__main__":
    main()
