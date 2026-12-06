"""Watch a trained DriveNet in the sim, on generated tracks or on the existing scenes.

    python -m donkey_seg_drive.live_drivenet --scene warren                      # model steers (latest run)
    python -m donkey_seg_drive.live_drivenet --seed 700001 --speed 15            # generated track, 15 m/s
    python -m donkey_seg_drive.live_drivenet --seed 700001 --mode shadow         # teacher drives, model predicts
    python -m donkey_seg_drive.live_drivenet --scene mini_monaco --run runs_drive/<run> --laps 2
    python -m donkey_seg_drive.live_drivenet --scene warren --mask sim           # sim's true mask: driving alone
    python -m donkey_seg_drive.live_drivenet --scene warren --lstm               # speed LSTM: throttle + brake (latest)
    python -m donkey_seg_drive.live_drivenet --seed 700001 --mode shadow --lstm  # LSTM vs teacher throttle / brake

Modes
  drive   the model's steering drives the car. Speed: with --lstm the speed LSTM's throttle and brake (fully
          learned); without it a constant target `--speed` held by the PI speed controller (control.py, deterministic).
  shadow  generated tracks only: the teacher drives (raceline, no perturbation) and the model predicts on the same
          frames; the window and the summary compare model vs teacher (steering error, road-state accuracy, and
          with --lstm throttle / brake / target-speed error).

Launch (drive mode with --lstm; `live:` in config.py, --launch-s): from a standstill (start line, after a reset) the
throttle is held at launch_throttle for launch_s seconds or until launch_speed, then the LSTM takes over. A
deterministic safety net decided by the user (the LSTM itself launches: throttle ~0.8-1.0 at 0 m/s in its training
data); --launch-s 0 turns it off.

--lstm [RUN]: the speed LSTM (runs_lstm/<run>, default the latest). Its DriveNet is the one it was trained on
(--run is only needed to override that, with a warning: the LSTM learned that DriveNet's probabilities).

Window: camera with the model's road mask | panel: predicted road state (banner + probability bars), steering
(model vs teacher in shadow mode), speed, latency, laps. Keys: ESC quit, R reset, SPACE pause, M mask,
UP/DOWN speed +-1 m/s (drive mode).
Laps are scored from ground truth (activeNode, and the centreline on generated tracks) and appended to
drive_results.jsonl with driver "drivenet".
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from donkey_seg_datagen.config import load_config as load_sim_config
from donkey_seg_datagen.masks import decode_seg
from donkey_seg_datagen.simlink import SimDisconnected, SimLink, SimSetupError

from .config import load_config
from .control import Controller
from .drivenet import FrozenSeg, build_drivenet
from .geometry import load_calib, to_world
from .raceline import compute_raceline
from .scoring import LapScore, centreline_distance
from .speed_lstm import LstmDriver
from .session import add_circuit_args, load_circuit, overrides_of
from .states import STATE_COLOURS, STATES, road_states
from .teacher import Teacher
from .track import Track


def latest_run(out_dir: str) -> Path:
    runs = sorted(p for p in Path(out_dir).glob("*_drivenet_*") if (p / "best.pt").exists())
    if not runs:
        raise SystemExit(f"no trained DriveNet in {out_dir}: run  python -m donkey_seg_drive.train_drivenet")
    return runs[-1]


class ModelDriver:
    """RGB frame + speed -> (steering, state probabilities, road probability mask)."""

    def __init__(self, run: Path, checkpoint: str, device, mask_source: str = "model"):
        ck = torch.load(run / checkpoint, map_location=device)
        self.cfg = ck["cfg"]
        self.device = device
        self.net = build_drivenet(self.cfg, len(STATES), tuple(ck["size"])).to(device).eval()
        self.net.load_state_dict(ck["model"])
        # mask_source "sim": the sim's ground-truth mask instead of SegNet's (diagnosis: segmentation or driving?)
        self.seg = FrozenSeg(self.cfg["segnet_run"], self.cfg["segnet_checkpoint"], device) \
            if self.cfg["input"] == "pred" and mask_source == "model" else None
        self.k = int(self.cfg["stack"])
        self.hist: deque = deque(maxlen=self.k)
        self.info = {"run": str(run), "epoch": ck["epoch"], "input": self.cfg["input"], "stack": self.k,
                     "val": ck.get("val")}
        self.ms = 0.0

    def reset(self) -> None:
        self.hist.clear()

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray, speed: float, gt_mask: np.ndarray | None = None):
        t0 = time.perf_counter()
        if self.seg is not None:
            x = torch.from_numpy(np.array(rgb)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
            prob = self.seg(x)[0, 0]
        else:
            prob = torch.from_numpy(gt_mask.astype(np.float32)).to(self.device)
        self.hist.append(prob)
        while len(self.hist) < self.k:
            self.hist.appendleft(self.hist[0])
        m = torch.stack(list(self.hist), 0)[None]
        s, lg, *vt = self.net(m, torch.tensor([speed], device=self.device, dtype=torch.float32))
        self.vt = float(vt[0][0]) if vt else None   # DriveNet's target speed (vt_head), m/s
        p = torch.softmax(lg[0].float(), 0).cpu().numpy()
        steer = float(s[0])
        mask = prob.float().cpu().numpy()
        self.ms = 1000 * (time.perf_counter() - t0)
        return steer, p, mask


def latest_lstm(out_dir: str) -> Path:
    runs = sorted(p for p in Path(out_dir).glob("*_lstm_*") if (p / "best.pt").exists())
    if not runs:
        raise SystemExit(f"no trained speed LSTM in {out_dir}: run  python -m donkey_seg_drive.train_lstm")
    return runs[-1]


class View:
    def __init__(self, pg, w: int, h: int, scale: int = 4):
        self.pg = pg
        self.cw, self.ch = w * scale, h * scale
        self.win = pg.display.set_mode((self.cw + 380, max(self.ch, 520)))
        pg.display.set_caption("DriveNet live")
        self.font = pg.font.SysFont("consolas", 16)
        self.big = pg.font.SysFont("consolas", 24, bold=True)

    def draw(self, rgb, mask, show_mask, probs, steer_m, steer_t, lines):
        pg = self.pg
        self.win.fill((25, 25, 25))
        img = rgb.astype(np.float32)
        if show_mask:
            a = (mask[..., None] * 0.4)
            img = img * (1 - a) + np.array([0, 255, 0]) * a
        self.win.blit(pg.transform.scale(pg.surfarray.make_surface(img.clip(0, 255).astype(np.uint8).swapaxes(0, 1)),
                                         (self.cw, self.ch)), (0, 0))
        x0 = self.cw + 10
        k = int(np.argmax(probs))
        col = lambda i: tuple(int(STATE_COLOURS[i][j:j + 2], 16) for j in (1, 3, 5))
        pg.draw.rect(self.win, col(k), (x0, 8, 360, 34))
        self.win.blit(self.big.render(f"{STATES[k]} {100 * probs[k]:.0f}%", True, (255, 255, 255)), (x0 + 8, 12))
        for i, p in enumerate(probs):                       # probability bars
            y = 50 + 18 * i
            pg.draw.rect(self.win, (60, 60, 60), (x0 + 120, y + 3, 230, 12))
            pg.draw.rect(self.win, col(i), (x0 + 120, y + 3, int(230 * p), 12))
            self.win.blit(self.font.render(STATES[i], True, (200, 200, 200)), (x0, y))
        y = 50 + 18 * len(STATES) + 12                       # steering bar: model (green) vs teacher (white)
        cx = x0 + 180
        pg.draw.rect(self.win, (60, 60, 60), (x0, y, 360, 16))
        pg.draw.line(self.win, (120, 120, 120), (cx, y - 3), (cx, y + 19), 1)
        pg.draw.rect(self.win, (90, 220, 90), (min(cx, cx + int(175 * steer_m)), y + 2, abs(int(175 * steer_m)), 12))
        if steer_t is not None:
            tx = cx + int(175 * steer_t)
            pg.draw.line(self.win, (255, 255, 255), (tx, y - 4), (tx, y + 20), 3)
        for j, (text, c) in enumerate(lines):
            self.win.blit(self.font.render(text, True, c), (x0, y + 28 + 20 * j))
        pg.display.flip()


def run(args, cfg: dict) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lstm = None
    if args.lstm:
        lstm = LstmDriver(latest_lstm(cfg["lstm"]["out_dir"]) if args.lstm == "latest" else Path(args.lstm), device)
        print(f"speed LSTM {Path(lstm.info['run']).name} (epoch {lstm.info['epoch']}, inputs {lstm.info['inputs']}, "
              f"window {lstm.window} frames), trained on DriveNet {lstm.drivenet_run.name}")
    if args.run:
        run_dir = Path(args.run)
        if lstm and run_dir.resolve() != lstm.drivenet_run.resolve():
            print(f"WARNING: DriveNet {run_dir.name} is not the one the LSTM was trained on ({lstm.drivenet_run.name})")
    else:
        run_dir = lstm.drivenet_run if lstm else latest_run(cfg["drivenet"]["out_dir"])
    model = ModelDriver(run_dir, args.checkpoint, device, args.mask)
    print(f"DriveNet {run_dir.name} (epoch {model.info['epoch']}, trained on {model.info['input']} masks, stack "
          f"{model.k}) on {device}; mask source now: {'SegNet' if model.seg is not None else 'sim ground truth'}")
    calib = load_calib(cfg["calib_file"])
    sim_cfg = load_sim_config(cfg["sim_config"])
    ctrl = Controller(cfg["control"], calib)
    link = SimLink(sim_cfg, str(Path(sim_cfg["output"]["dir"]) / "_logs"))
    pg = view = None
    stats = {"frames": 0, "abs_err": 0.0, "state_ok": 0, "cm": np.zeros((len(STATES), len(STATES)), np.int64),
             "thr_err": 0.0, "brk_err": 0.0, "vt_err": 0.0}
    try:
        link.start()
        if not args.no_view:
            import pygame as pg
            pg.init()
            view = View(pg, int(sim_cfg["camera"]["img_w"]), int(sim_cfg["camera"]["img_h"]))
        circuit, info = load_circuit(link, sim_cfg, args.scene, args.seed, args.overrides)
        track = Track.from_track_info(info) if info else None
        teacher = None
        if args.mode == "shadow":
            rl = compute_raceline(track, calib, cfg)
            teacher = Teacher(cfg, calib, track, rl, road_states(track, cfg), False, np.random.default_rng(0))
        score = LapScore(track.width if track else None, cfg["car"]["half_width"], info["length"] if info else None,
                         info.get("nodes") if info else None)
        speed_src = "speed LSTM" if lstm else f"constant target speed {args.speed} m/s (PI, deterministic)"
        print(f"{circuit}: mode {args.mode}" + (f", {speed_src}" if args.mode == "drive" else ""))
        discard_until = time.time() + float(sim_cfg["sim"]["discard_s"])
        need_ref, paused, show_mask, slow_since, stop, v_set = True, False, True, None, None, args.speed
        lc = cfg["live"]
        launch_s = lc["launch_s"] if args.launch_s is None else args.launch_s
        launch_until, n_launch = 0.0, 0
        trace_p = Path(cfg["live"]["trace_dir"]) / f"{time.strftime('%Y%m%d-%H%M%S')}_{circuit}_{args.mode}.csv"
        trace_p.parent.mkdir(parents=True, exist_ok=True)
        trace_f = open(trace_p, "w", encoding="utf-8", newline="")
        trace_f.write("t,speed,steer,state," + ",".join(f"p_{s}" for s in STATES) +
                      ",net_vt,lstm_thr,lstm_brk,lstm_vt,thr,brk,launch,reset,pos_x,pos_z" + "\n")
        print(f"frame log -> {trace_p}")
        t_wall0 = time.time()
        while stop is None:
            if view:
                for e in pg.event.get():
                    if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                        stop = "quit"
                    elif e.type == pg.KEYDOWN:
                        if e.key == pg.K_SPACE:
                            paused = not paused
                        elif e.key == pg.K_m:
                            show_mask = not show_mask
                        elif e.key == pg.K_r:
                            link.reset_car()
                            score.car_reset()
                            discard_until = time.time() + float(sim_cfg["sim"]["discard_s"])
                        elif e.key in (pg.K_UP, pg.K_DOWN):
                            v_set = max(2.0, v_set + (1.0 if e.key == pg.K_UP else -1.0))
            _, raw = link.next_frame()
            msg = to_world(raw)
            if time.time() < discard_until or paused:
                link.control(0.0, 0.0, 1.0)
                need_ref = True
                continue
            if need_ref:
                model.reset()
                ctrl.reset()
                if lstm:
                    lstm.reset()
                if teacher:
                    teacher.on_reset(msg)
                if lstm and launch_s > 0:        # standing start: deterministic launch (see the module doc)
                    launch_until = time.time() + launch_s
                need_ref = False
            v = float(msg["speed"])
            rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(raw["image"]))).convert("RGB"))
            gt = decode_seg(raw["image_seg"]) if model.seg is None or args.mode == "shadow" else None
            steer_m, probs, mask = model(rgb, v, gt)
            thr_l = brk_l = vt_l = None
            if lstm:
                thr_l, brk_l, vt_l = lstm(probs, v, steer_m, model.vt)
            steer_t, state_t = None, None
            if teacher:
                out = teacher.step(msg)
                steer_t, state_t = out["label"]["steering"], out["label"]["state"]
                ex = out["exec"]
                link.control(ex["steering"], ex["throttle"], ex["brake"])
                stats["frames"] += 1
                stats["abs_err"] += abs(steer_m - steer_t)
                stats["cm"][state_t, int(np.argmax(probs))] += 1
                if lstm:
                    stats["thr_err"] += abs(thr_l - out["label"]["throttle"])
                    stats["brk_err"] += abs(brk_l - out["label"]["brake"])
                    stats["vt_err"] += abs(vt_l - out["label"]["v_target"])
            elif lstm:
                launching = time.time() < launch_until and v < lc["launch_speed"]
                if launching:
                    thr, brk = float(lc["launch_throttle"]), 0.0
                    n_launch += 1
                else:
                    launch_until = 0.0                    # over once the speed is reached
                    thr, brk = thr_l, brk_l
                link.control(float(np.clip(steer_m, -1, 1)), thr, brk)
            else:
                thr, brk = ctrl.speed(v_set, v, 0.05)
                link.control(float(np.clip(steer_m, -1, 1)), thr, brk)
            if args.mode == "drive":
                launching_now = bool(lstm) and time.time() < launch_until
                trace_f.write(f"{time.time() - t_wall0:.3f},{v:.2f},{steer_m:.4f},{STATES[int(np.argmax(probs))]},"
                              + ",".join(f"{q:.3f}" for q in probs)
                              + (f",{model.vt:.2f}" if model.vt is not None else ",")
                              + (f",{thr_l:.3f},{brk_l:.3f},{vt_l:.2f}" if lstm else ",,,")
                              + f",{thr:.3f},{brk:.3f},{int(launching_now)},{score.resets_total},"
                              f"{msg.get('pos_x', 0):.2f},{msg.get('pos_z', 0):.2f}" + "\n")
                trace_f.flush()
            lap = score.update(msg)
            if lap:
                print(f"  lap {lap['lap']}: {lap['time_s']:.2f} s{' (standing start)' if lap['standing_start'] else ''}"
                      f", mean {lap['mean_speed']:.1f} m/s, max cte {lap['max_cte']:.2f}"
                      + (f", wheel over edge {lap['edge_frames']}, off road {lap['off_track_frames']}" if track else ""))
                if args.laps and len(score.laps) >= args.laps:
                    stop = "laps done"
            off_road = track is not None and centreline_distance(track.nodes, msg["pos_x"], msg["pos_z"]) > \
                track.width / 2 + cfg["teacher"]["off_road_m"]
            now = time.time()
            slow_since = (slow_since or now) if v < 1.0 else None
            if off_road or (slow_since and now - slow_since > cfg["teacher"]["stuck_s"]):
                print(f"  {'off the road' if off_road else 'stuck'} -> reset_car")
                link.reset_car()
                score.car_reset()
                slow_since = None
                discard_until = time.time() + float(sim_cfg["sim"]["discard_s"])
                need_ref = True
            if args.max_time and now - t_wall0 > args.max_time:
                stop = "time limit"
            if view:
                lines = [(f"circuit  {circuit}  ({args.mode})", (230, 230, 230)),
                         (f"steer    model {steer_m:+.2f}" + (f"  teacher {steer_t:+.2f}" if steer_t is not None else ""),
                          (120, 230, 120)),
                         (f"speed    {v:5.1f} m/s" + (f"  set {v_set:.0f} (UP/DOWN)" if not (teacher or lstm) else ""),
                          (230, 230, 230))]
                if lstm:
                    lines += [(f"lstm     thr {thr_l:.2f}  brk {brk_l:.2f}  v_tgt {vt_l:4.1f}", (120, 200, 255))]
                    if not teacher and time.time() < launch_until:
                        lines += [(f"LAUNCH   throttle {lc['launch_throttle']:.1f} (deterministic)", (255, 170, 60))]
                    if teacher:
                        lb = out["label"]
                        lines += [(f"teacher  thr {lb['throttle']:.2f}  brk {lb['brake']:.2f}  v_tgt {lb['v_target']:4.1f}",
                                   (230, 230, 230))]
                if teacher:
                    n = max(stats["frames"], 1)
                    lines += [(f"teacher  {STATES[state_t]}", (230, 230, 230)),
                              (f"running  steer MAE {stats['abs_err'] / n:.3f}  state acc "
                               f"{100 * np.trace(stats['cm']) / n:.1f} %", (255, 210, 90))]
                best = min((l["time_s"] for l in score.laps), default=None)
                lines += [(f"model    {model.ms:5.1f} ms/frame" + (f"  lstm {lstm.ms:4.1f} ms" if lstm else ""),
                           (160, 160, 160)),
                          (f"laps     {len(score.laps)}" + (f"  best {best:.2f} s" if best else ""), (120, 230, 120)),
                          (f"resets   {score.resets_total}", (230, 230, 230)),
                          ("PAUSED" if paused else "", (255, 120, 120)),
                          ("ESC quit  R reset  SPACE pause  M mask", (140, 140, 140))]
                view.draw(rgb, mask, show_mask, probs, steer_m, steer_t, lines)
    except SimSetupError as e:
        raise SystemExit(f"sim setup failed: {e}")
    except SimDisconnected as e:
        raise SystemExit(f"lost the sim: {e}")
    finally:
        try:
            link.control(0.0, 0.0, 1.0)
            link.send({"msg_type": "seg_config", "enabled": "0"})
        except Exception:
            pass
        link.shutdown()
        if pg:
            pg.quit()
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "driver": "drivenet", "mode": args.mode, "circuit": circuit,
           "mask": args.mask,
           "run": str(run_dir), "lstm": lstm.info["run"] if lstm else None,
           "launch": {"s": launch_s, "throttle": cfg["live"]["launch_throttle"], "speed": cfg["live"]["launch_speed"],
                      "frames": n_launch} if lstm and args.mode == "drive" else None,
           "speed_set": args.speed if args.mode == "drive" and not lstm else None, "laps": score.laps,
           "resets": score.resets_total, "stopped": stop}
    if teacher and stats["frames"]:
        cm = stats["cm"]
        rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
        res["shadow"] = {"frames": stats["frames"], "steer_mae": round(stats["abs_err"] / stats["frames"], 4),
                         "state_acc": round(float(np.trace(cm) / cm.sum()), 4),
                         "state_recall": {STATES[i]: round(float(rec[i]), 3) for i in range(len(STATES)) if cm[i].sum()}}
        if lstm:
            n = stats["frames"]
            res["shadow"].update(throttle_mae=round(stats["thr_err"] / n, 4), brake_mae=round(stats["brk_err"] / n, 4),
                                 vtarget_mae=round(stats["vt_err"] / n, 3))
        print(f"shadow: {stats['frames']} frames, steering MAE {res['shadow']['steer_mae']:.4f}, state accuracy "
              f"{100 * res['shadow']['state_acc']:.1f} %, recall {res['shadow']['state_recall']}")
        if lstm:
            print(f"        LSTM throttle MAE {res['shadow']['throttle_mae']:.4f}, brake MAE "
                  f"{res['shadow']['brake_mae']:.4f}, target speed MAE {res['shadow']['vtarget_mae']:.2f} m/s")
    if score.laps or res.get("shadow"):
        with open(cfg["results_file"], "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
    print(f"{stop}: {len(score.laps)} laps, {score.resets_total} resets")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="drive.yaml")
    add_circuit_args(ap)
    ap.add_argument("--run", help="runs_drive/<run> (default: the latest with a best.pt)")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--mode", choices=["drive", "shadow"], default="drive")
    ap.add_argument("--mask", choices=["model", "sim"], default="model",
                    help="sim = feed the sim's ground-truth mask instead of SegNet's (diagnosis)")
    ap.add_argument("--lstm", nargs="?", const="latest", help="speed LSTM run (no value: the latest) drives "
                    "throttle / brake (drive mode) or is compared with the teacher (shadow mode)")
    ap.add_argument("--launch-s", type=float, help="drive mode with --lstm: seconds of launch throttle after a "
                    "standstill (default live.launch_s; 0 = off)")
    ap.add_argument("--speed", type=float, default=12.0, help="drive mode without --lstm: constant target speed, m/s")
    ap.add_argument("--laps", type=int, default=0)
    ap.add_argument("--max-time", type=float, default=0)
    ap.add_argument("--no-view", action="store_true")
    args = ap.parse_args(argv)
    args.overrides = overrides_of(args)
    if args.mode == "shadow" and args.seed is None:
        ap.error("shadow mode needs a generated track (--seed): the teacher needs the track geometry")
    if args.overrides and args.seed is None:
        ap.error("look overrides need --seed")
    if args.no_view and not (args.laps or args.max_time):
        ap.error("--no-view needs --laps or --max-time")
    run(args, load_config(args.config))


if __name__ == "__main__":
    main()
