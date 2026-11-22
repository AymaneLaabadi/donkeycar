"""Test a trained model live in the simulator: you drive, the model segments every frame.

    python -m donkey_seg_train.live --run runs/<run> --scene mini_monaco      # an eval scene
    python -m donkey_seg_train.live --run runs/<run> --seed 777777            # a generated track
    python -m donkey_seg_train.live --run runs/<run> --seed 777777 --surface carpet --edge-color red
    python -m donkey_seg_train.live --run runs/<run> --list                   # eval scenes + train/test seeds

Window: camera | model prediction | errors against the sim's own road mask (red = predicted road
that isn't, blue = missed road). The panel shows the IoU of the session so far, whether the circuit
was seen in training, and the model's latency. Seeds outside the train and test seed ranges of
data_generation_config.yaml are tracks no model has ever seen. Look options (--surface, --edge-color, ...)
are sent as gen_track overrides; everything else (layout, other colours) still comes from the seed.

Keys: arrows / WASD or gamepad drive, R reset car, C clear stats, ESC quit.
On quit, a summary line is appended to runs/<run>/live_results.jsonl (to compare models later).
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

from donkey_seg_datagen.collect import Controls
from donkey_seg_datagen.config import load_config as load_sim_config
from donkey_seg_datagen.masks import decode_seg, road_edge
from donkey_seg_datagen.simlink import SimDisconnected, SimLink, SimSetupError
from donkey_seg_datagen.tracks import CENTRE_MODES, COLOURS, OUTDOOR_GROUNDS, SURFACE_VARIANTS, SURFACES

from .evaluate import load_model

PANEL_W = 300
WHITE, GRAY, GREEN, YELLOW = (230, 230, 230), (150, 150, 150), (120, 230, 120), (255, 210, 90)


class Segmenter:
    """Trained model -> road probability for one RGB frame."""

    def __init__(self, run_dir: Path, checkpoint: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, ckpt = load_model(run_dir, checkpoint, self.device)
        self.cfg, self.epoch = ckpt["cfg"], ckpt["epoch"]
        self.ms = 0.0
        for _ in range(3):                       # warm-up: the first CUDA calls are slow (kernel loading)
            self(np.zeros((120, 160, 3), np.uint8))
        self.ms = 0.0

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        x = torch.tensor(rgb, device=self.device).permute(2, 0, 1)[None].float() / 255.0   # copies (PIL arrays are read-only)
        prob = torch.sigmoid(self.model(x))[0, 0].cpu().numpy()    # .cpu() waits for the GPU -> honest timing
        self.ms = 0.9 * self.ms + 0.1 * (time.perf_counter() - t0) * 1000 if self.ms else (time.perf_counter() - t0) * 1000
        return prob


class Stats:
    """Pixel counts summed over the session (same IoU definition as evaluate.py) + recent per-frame IoU."""

    def __init__(self):
        self.tp = self.fp = self.fn = self.frames = 0
        self.recent = deque(maxlen=100)

    def add(self, pred: np.ndarray, road: np.ndarray) -> float:
        tp, fp, fn = int((pred & road).sum()), int((pred & ~road).sum()), int((~pred & road).sum())
        self.tp, self.fp, self.fn, self.frames = self.tp + tp, self.fp + fp, self.fn + fn, self.frames + 1
        iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
        self.recent.append(iou)
        return iou

    @property
    def iou(self) -> float:
        return self.tp / max(self.tp + self.fp + self.fn, 1)

    def summary(self) -> dict:
        return {"frames": self.frames, "iou": round(self.iou, 4),
                "precision": round(self.tp / max(self.tp + self.fp, 1), 4),
                "recall": round(self.tp / max(self.tp + self.fn, 1), 4)}


def seen_in_training(data_root: Path, circuit_id: str) -> bool | None:
    """True/False from the train plan; None if the plan is not on this machine."""
    plan = data_root / "train" / "plan.json"
    if not plan.exists():
        return None
    return circuit_id in {c["id"] for c in json.loads(plan.read_text(encoding="utf-8"))["circuits"]}


def list_circuits(sim_cfg: dict, data_root: Path) -> None:
    print("eval scenes (--scene, never trained on):", ", ".join(sim_cfg["eval_scenes"]))
    for split, s in sim_cfg["splits"].items():
        if s["kind"] != "generated":
            continue
        plan = data_root / split / "plan.json"
        circuits = json.loads(plan.read_text(encoding="utf-8"))["circuits"] if plan.exists() else []
        print(f"{split:<6} seed range {s['seed_range']}, {len(circuits)} circuits"
              + ("" if circuits else " (no plan.json yet)"))
        for c in circuits:
            forced = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in (c.get("overrides") or {}).items())
            print(f"         --seed {c['seed']:<7d} {forced}")
    print("any --seed outside those ranges is a track no model has seen")


# ---------------------------------------------------------------------------- drawing
def error_view(rgb: np.ndarray, pred: np.ndarray, road: np.ndarray) -> np.ndarray:
    out = (rgb * 0.5).astype(np.uint8)                           # dimmed so the errors stand out
    out[pred & road] = (rgb[pred & road] * 0.5 + np.array([0, 120, 0])).astype(np.uint8)
    out[pred & ~road] = (255, 40, 40)
    out[~pred & road] = (40, 110, 255)
    return out


def prediction_view(rgb: np.ndarray, prob: np.ndarray) -> np.ndarray:
    pred = prob > 0.5
    out = rgb.astype(np.float32)
    out[pred] = 0.55 * out[pred] + 0.45 * np.array([0, 255, 0])
    out[road_edge(pred.astype(np.uint8))] = (255, 255, 0)
    return out.astype(np.uint8)


class Window:
    def __init__(self, pg, w: int, h: int, scale: int):
        self.pg, self.size = pg, (w * scale, h * scale)
        self.win = pg.display.set_mode((3 * self.size[0] + PANEL_W, self.size[1] + 28))
        pg.display.set_caption("donkey-seg live test")
        self.font = pg.font.SysFont("consolas", 17)

    def draw(self, views: list[tuple[str, np.ndarray]], lines: list[tuple[str, tuple]]) -> None:
        pg = self.pg
        self.win.fill((25, 25, 25))
        for i, (title, img) in enumerate(views):
            x = i * self.size[0]
            self.win.blit(pg.transform.scale(pg.surfarray.make_surface(img.swapaxes(0, 1)), self.size), (x, 28))
            self.win.blit(self.font.render(title, True, GRAY), (x + 8, 5))
        for j, (text, color) in enumerate(lines):
            self.win.blit(self.font.render(text, True, color), (3 * self.size[0] + 12, 10 + 22 * j))
        pg.display.flip()


# ---------------------------------------------------------------------------- session
def load_circuit(link: SimLink, sim_cfg: dict, scene: str | None, seed: int | None,
                 overrides: dict | None = None) -> str:
    """Load the chosen circuit; returns its circuit id (same naming as the collector)."""
    if seed is not None:
        link.ensure_scene(sim_cfg["generated_scene"])
        link.configure(sim_cfg["car"], sim_cfg["camera"])
        info = link.gen_track(seed, overrides)
        print(f"track: {info['surface_variant']} edge {info['edge_color']} centre {info['centre_mode']} "
              f"ground {info['ground']} width {info['road_width']:.1f} m, {info['corners']} corners")
        return f"gen_s{seed}"
    link.ensure_scene(scene)
    link.configure(sim_cfg["car"], sim_cfg["camera"])
    return scene


def run(args) -> None:
    import pygame as pg

    seg = Segmenter(args.run, args.checkpoint)
    sim_cfg = load_sim_config(args.sim_config)
    data_root = Path(seg.cfg["data"]["root"])
    cam = sim_cfg["camera"]
    link = SimLink(sim_cfg, str(Path(sim_cfg["output"]["dir"]) / "_logs"))
    pg.init()
    win = Window(pg, int(cam["img_w"]), int(cam["img_h"]), args.scale)
    controls = Controls(pg, sim_cfg["manual"])
    stats = Stats()
    min_speed, discard_s = float(sim_cfg["filters"]["min_speed"]), float(sim_cfg["sim"]["discard_s"])

    link.start()
    try:
        circuit = load_circuit(link, sim_cfg, args.scene, args.seed, args.overrides)
        seen = seen_in_training(data_root, circuit)
        print(f"model {seg.cfg['train'].get('model', 'small_unet')} ({args.run.name}/{args.checkpoint}, "
              f"epoch {seg.epoch}) on {circuit}, seen in training: {seen}")
        discard_until, t_prev, fps = time.time() + discard_s, time.time(), 0.0
        while True:
            for e in pg.event.get():
                if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                    link.control(0, 0, 1)
                    return
                if e.type == pg.KEYDOWN and e.key == pg.K_r:
                    link.reset_car()
                    discard_until = time.time() + discard_s
                elif e.type == pg.KEYDOWN and e.key == pg.K_c:
                    stats = Stats()

            _, msg = link.next_frame()
            now = time.time()
            dt, t_prev = min(now - t_prev, 0.2), now
            fps = 0.9 * fps + 0.1 / max(dt, 1e-3) if fps else 1 / max(dt, 1e-3)
            rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(msg["image"]))).convert("RGB"))
            prob = seg(rgb)
            pred = prob > 0.5
            road = decode_seg(msg["image_seg"]) == 1 if "image_seg" in msg else None

            # Score only frames the collector would have kept: moving, not just after a reset, no crash.
            counted = (road is not None and now >= discard_until and float(msg.get("speed", 0)) >= min_speed
                       and msg.get("hit", "none") in ("none", None, ""))
            frame_iou = stats.add(pred, road) if counted else None

            link.control(*controls.update(dt))
            views = [("camera", rgb), ("model prediction", prediction_view(rgb, prob))]
            views.append(("errors: red = false road, blue = missed", error_view(rgb, pred, road))
                         if road is not None else ("no ground truth (image_seg missing)", rgb))
            recent = np.mean(stats.recent) if stats.recent else float("nan")
            win.draw(views, [
                (f"circuit  {circuit}", WHITE),
                (f"seen in training: {'?' if seen is None else ('yes' if seen else 'NO')}", YELLOW if seen is False else GRAY),
                (f"model    {seg.cfg['train'].get('model', 'small_unet')}", WHITE),
                (f"         {args.run.name[:26]}", GRAY),
                ("", WHITE),
                (f"IoU session   {stats.iou:.3f}", GREEN),
                (f"IoU last 100  {recent:.3f}", WHITE),
                (f"IoU frame     {'-' if frame_iou is None else f'{frame_iou:.3f}'}", WHITE),
                (f"frames scored {stats.frames}", GRAY),
                ("", WHITE),
                (f"model    {seg.ms:5.1f} ms ({seg.device.type})", WHITE),
                (f"loop     {fps:5.1f} fps", WHITE),
                (f"speed    {float(msg.get('speed', 0)):.2f}", WHITE),
                ("", WHITE),
                ("R reset   C clear stats", GRAY),
                ("ESC quit (saves summary)", GRAY),
            ])
    finally:
        if stats.frames:
            result = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "checkpoint": args.checkpoint,
                      "epoch": seg.epoch, "circuit": circuit, "seen_in_training": seen, **stats.summary()}
            with open(args.run / "live_results.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(result) + "\n")
            print("live result:", result)
        try:
            link.send({"msg_type": "seg_config", "enabled": "0"})
        except Exception:
            pass
        link.shutdown()
        pg.quit()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="run folder, e.g. runs/20261114-004802_unet_resnet34_aug")
    ap.add_argument("--checkpoint", default="best.pt", help="best.pt (default) or last.pt")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--scene", help="eval scene from data_generation_config.yaml eval_scenes (see --list)")
    where.add_argument("--seed", type=int, help="generated track from this seed (gen_track)")
    where.add_argument("--list", action="store_true", help="list scenes and the seeds already used, then exit")
    ap.add_argument("--sim-config", default="data_generation_config.yaml", help="sim / car / camera / keys settings")
    ap.add_argument("--scale", type=int, default=3, help="window zoom of each 160x120 view")
    look = ap.add_argument_group("gen_track look overrides (with --seed)")
    look.add_argument("--surface", choices=SURFACES)
    look.add_argument("--surface-variant", choices=[v for vs in SURFACE_VARIANTS.values() for v in vs])
    look.add_argument("--edge-color", choices=COLOURS)
    look.add_argument("--centre-mode", choices=CENTRE_MODES)
    look.add_argument("--centre-color", choices=COLOURS)
    look.add_argument("--ground", choices=OUTDOOR_GROUNDS + ("carpet",))
    look.add_argument("--road-width", type=float, help="3.5 - 13.5 m")
    args = ap.parse_args(argv)
    keys = ("surface", "surface_variant", "edge_color", "centre_mode", "centre_color", "ground", "road_width")
    args.overrides = {k: getattr(args, k) for k in keys if getattr(args, k) is not None}

    sim_cfg = load_sim_config(args.sim_config)
    if args.list:
        list_circuits(sim_cfg, Path(sim_cfg["output"]["dir"]))
        return
    if args.scene is None and args.seed is None:
        ap.error("choose a circuit: --scene NAME or --seed N (see --list)")
    if args.scene is not None and args.scene not in sim_cfg["eval_scenes"]:
        ap.error(f"--scene must be one of eval_scenes {sim_cfg['eval_scenes']}")
    if args.overrides and args.seed is None:
        ap.error("look overrides (--surface ...) need --seed")
    try:
        run(args)
    except SimSetupError as e:
        raise SystemExit(f"sim setup failed: {e}")
    except SimDisconnected as e:
        raise SystemExit(f"lost the sim: {e}")


if __name__ == "__main__":
    main()
