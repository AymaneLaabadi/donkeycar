"""Dataset checks for every split under --root (or --split ...).

    python -m donkey_seg_datagen.verify [--root generated_data_v2] [--split train]

Errors (-> FAIL):
  files     missing files, mask not single-channel or values outside {0,1}, image/mask size mismatch,
            image size != camera config, road_frac in meta != mask, files without meta rows
  tracks    a started generated circuit without track_info.json, track_info without the new-build keys
            or not ok, track_info seed != plan seed, a forced override (plan) != track_info value,
            meta 'track' != track_info
  splits    a 'generated' split with a non-generated circuit, a 'scenes' split with a scene outside
            eval_scenes, an eval scene in a generated split (train/test), a seed used twice, wrong
            seen_in_train flag
Reported: frames per circuit vs target, circuits/frames by surface, surface_variant, edge_color,
centre_mode and ground, road_width/corners/length ranges, frames by eval scene, road-fraction histogram.
Warnings (no FAIL): a surface family with 0 (or < 2) circuits in train.

A plan.json without 'kind' is the old layout (generated_data/, old sim build): only the file checks run.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .index import load_plan, splits
from .io_utils import read_meta
from .tracks import COLOURS, CENTRE_MODES, LOOK_KEYS, NEW_TRACK_KEYS, OUTDOOR_GROUNDS, SURFACE_VARIANTS, \
    SURFACES, override_mismatches

DIST_KEYS = ("surface", "surface_variant", "edge_color", "centre_mode", "ground")
ORDER = {"surface": SURFACES, "surface_variant": tuple(v for vs in SURFACE_VARIANTS.values() for v in vs),
         "edge_color": COLOURS, "centre_mode": CENTRE_MODES, "ground": OUTDOOR_GROUNDS + ("carpet",)}


def check_frames(root: Path, split: str, c: dict, cam: dict | None, errors: list[str]) -> tuple[list[dict], list[float]]:
    d = root / split / c["id"]
    rows = read_meta(d)
    fracs, listed = [], set()
    for r in rows:
        name = f"{split}/{c['id']}/{r['frame']:06d}"
        ip, mp = d / r["image_file"], d / r["mask_file"]
        listed |= {r["image_file"], r["mask_file"]}
        if not ip.exists() or not mp.exists():
            errors.append(f"{name}: missing image or mask")
            continue
        m_im, im = Image.open(mp), Image.open(ip)
        m = np.asarray(m_im)
        if m_im.mode != "L":
            errors.append(f"{name}: mask mode {m_im.mode}, expected L")
        if not set(np.unique(m).tolist()) <= {0, 1}:
            errors.append(f"{name}: mask values {np.unique(m).tolist()} not in {{0,1}}")
        if im.size != (m.shape[1], m.shape[0]):
            errors.append(f"{name}: image {im.size} != mask {m.shape[1]}x{m.shape[0]}")
        if cam and im.size != (int(cam["img_w"]), int(cam["img_h"])):
            errors.append(f"{name}: image {im.size} != camera {cam['img_w']}x{cam['img_h']}")
        f = float(m.mean())
        if abs(f - r["road_frac"]) > 1e-5:
            errors.append(f"{name}: meta road_frac {r['road_frac']} != mask {f:.6f}")
        if "seen_in_train" in c and r.get("seen_in_train") != c["seen_in_train"]:
            errors.append(f"{name}: seen_in_train {r.get('seen_in_train')} != plan {c['seen_in_train']}")
        fracs.append(f)
    if d.exists():
        on_disk = {f"{s}/{p.name}" for s in ("images", "masks") for p in (d / s).glob("*")}
        if on_disk - listed:
            errors.append(f"{split}/{c['id']}: {len(on_disk - listed)} files without meta rows")
    return rows, fracs


def check_track(root: Path, split: str, c: dict, rows: list[dict], errors: list[str]) -> dict | None:
    """track_info.json of a generated circuit vs plan and meta rows. Returns it (None if absent)."""
    d = root / split / c["id"]
    where = f"{split}/{c['id']}"
    p = d / "track_info.json"
    if not p.exists():
        if d.exists():                   # setup_circuit writes it before the first frame
            errors.append(f"{where}: no track_info.json")
        return None
    info = json.loads(p.read_text(encoding="utf-8"))
    missing = [k for k in NEW_TRACK_KEYS if k not in info]
    if missing:
        errors.append(f"{where}: track_info has no {missing} (recorded with the old sim build?)")
    if info.get("ok") is not True:
        errors.append(f"{where}: track_info ok = {info.get('ok')!r}")
    if info.get("seed") is None or int(info["seed"]) != int(c["seed"]):
        errors.append(f"{where}: track_info seed {info.get('seed')} != plan seed {c['seed']}")
    for m in override_mismatches(info, c.get("overrides")):
        errors.append(f"{where}: {m}")
    want = {k: info.get(k) for k in LOOK_KEYS}
    bad = [r["frame"] for r in rows if r.get("track") != want]
    if bad:
        errors.append(f"{where}: {len(bad)} meta rows whose 'track' != track_info (first frame {bad[0]})")
    return info


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:3.0f}%" if b else "  -%"


def print_distributions(looks: list[tuple[dict, int]]) -> None:
    """looks: (track dict, frames) per generated circuit."""
    n_c, n_f = len(looks), max(sum(f for _, f in looks), 0)
    for key in DIST_KEYS:
        circ, frames = Counter(), Counter()
        for t, f in looks:
            v = t.get(key) or "?"
            circ[v] += 1
            frames[v] += f
        order = [v for v in ORDER[key] if v in circ] + sorted(v for v in circ if v not in ORDER[key])
        print(f"  by {key}:")
        for v in order:
            print(f"    {v:18s} {circ[v]:3d} circuits ({pct(circ[v], n_c)})  {frames[v]:6d} frames ({pct(frames[v], n_f)})")
    for key in ("road_width", "corners", "length"):
        vals = [float(t[key]) for t, _ in looks if t.get(key) is not None]
        if vals:
            print(f"  {key:10s} min {min(vals):7.2f}  median {float(np.median(vals)):7.2f}  max {max(vals):7.2f}"
                  f"  ({len(vals)} tracks)")


def check_split(root: Path, split: str, errors: list[str], warnings: list[str]) -> list[float]:
    plan = load_plan(root, split)
    man_p = root / split / "manifest.json"
    cam = json.loads(man_p.read_text(encoding="utf-8"))["config"]["camera"] if man_p.exists() else None
    kind = plan.get("kind")
    eval_scenes = set(plan.get("eval_scenes") or [])
    fracs: list[float] = []
    looks: list[tuple[dict, int]] = []
    by_scene: list[tuple[str, int]] = []
    head = f"kind {kind}" if kind else "LEGACY layout (old sim build): new-format checks skipped"
    seeds = f", plan_seed {plan['plan_seed']}" if "plan_seed" in plan else ""
    print(f"\n=== {split} ({len(plan['circuits'])} circuits, {head}{seeds}) ===")
    print(f"  {'#':>3} {'circuit':24s} {'type':10s} {'frames':>12s}  {'status':8s} look")
    for c in plan["circuits"]:
        d = root / split / c["id"]
        rows, f = check_frames(root, split, c, cam, errors)
        fracs += f
        info, desc = None, ""
        if kind:
            if kind == "generated" and c["type"] != "generated":
                errors.append(f"{split}/{c['id']}: '{c['type']}' circuit in a generated split")
            if kind == "generated" and (c["id"] in eval_scenes or c["scene"] in eval_scenes):
                errors.append(f"{split}/{c['id']}: eval scene {c['scene']} in generated split {split}")
            if kind == "scenes" and (c["type"] != "existing" or c["scene"] not in eval_scenes):
                errors.append(f"{split}/{c['id']}: scenes split may only hold eval_scenes {sorted(eval_scenes)}")
            if c["type"] == "generated":
                info = check_track(root, split, c, rows, errors)
                t = {k: info.get(k) for k in (*LOOK_KEYS, "length")} if info else dict(c.get("overrides") or {})
                looks.append((t, len(rows)))
                desc = (f"{t.get('surface_variant') or t.get('surface') or '?'} edge={t.get('edge_color') or '?'} "
                        f"centre={t.get('centre_mode') or '?'} ground={t.get('ground') or '?'}"
                        + ("" if info else "  (planned, no track_info yet)"))
            else:
                by_scene.append((c["scene"], len(rows)))
                bad = [r["frame"] for r in rows if r.get("track") != {"scene": c["scene"]}]
                if bad:
                    errors.append(f"{split}/{c['id']}: {len(bad)} meta rows without track {{'scene': ...}}")
        status = "skipped" if (d / "SKIPPED.json").exists() else \
            "done" if len(rows) >= c["frames"] else "partial" if rows else "todo"
        print(f"  {c['index'] + 1:3d} {c['id']:24s} {c['type']:10s} {len(rows):5d} / {c['frames']:<5d}  {status:8s} {desc}")

    n_f = sum(len(read_meta(root / split / c["id"])) for c in plan["circuits"])
    print(f"  frames: {n_f} / {sum(c['frames'] for c in plan['circuits'])} target")
    if looks:
        print_distributions(looks)
    if by_scene:
        print("  by scene:")
        for sc, n in by_scene:
            print(f"    {sc:18s} {n:6d} frames ({pct(n, n_f)})")
    if kind == "generated" and split == "train":
        fam = Counter(t.get("surface") for t, _ in looks if t.get("surface"))
        for s in SURFACES:
            if fam[s] == 0:
                warnings.append(f"train has 0 circuits with surface {s}")
            elif fam[s] < 2:
                warnings.append(f"train has only {fam[s]} circuit with surface {s} (< 2)")
    return fracs


def default_root() -> str:
    """output.dir of ./data_generation_config.yaml, else 'out'."""
    try:
        from .config import load_config
        return load_config("data_generation_config.yaml")["output"]["dir"]
    except (OSError, SystemExit, KeyError):
        return "out"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="default: output.dir of ./data_generation_config.yaml")
    ap.add_argument("--split", action="append", help="default: every split with a plan.json")
    args = ap.parse_args(argv)
    root = Path(args.root or default_root())
    names = args.split or splits(root)
    if not names:
        print(f"no plan.json under {root}")
        return 2
    print(f"dataset: {root.resolve()}")
    errors: list[str] = []
    warnings: list[str] = []
    fracs: list[float] = []
    for s in names:
        fracs += check_split(root, s, errors, warnings)

    seed_owner = defaultdict(list)                  # seeds are never reused (across or within splits)
    eval_scenes, gen_splits = set(), {}
    for s in splits(root):
        plan = load_plan(root, s)
        eval_scenes |= set(plan.get("eval_scenes") or [])
        gen_splits[s] = plan.get("kind")
        for c in plan["circuits"]:
            if c["type"] == "generated":
                seed_owner[c["seed"]].append(s)
    for seed, owners in seed_owner.items():
        if len(owners) > 1:
            errors.append(f"seed {seed} used {len(owners)} times (splits {sorted(owners)})")
    for s, kind in gen_splits.items():           # no eval scene in a generated (train/test) split
        if kind == "generated":
            leaked = {c["scene"] for c in load_plan(root, s)["circuits"]} & eval_scenes
            if leaked:
                errors.append(f"eval scenes {sorted(leaked)} appear in {s}")
    print(f"\ngen_track seeds: {len(seed_owner)} across {splits(root)}; "
          f"reused: {sum(len(o) > 1 for o in seed_owner.values())}")

    if fracs:
        f = np.array(fracs)
        print(f"\nroad fraction ({len(f)} frames): min {f.min():.3f}  median {np.median(f):.3f}  "
              f"mean {f.mean():.3f}  max {f.max():.3f}")
        hist, edges = np.histogram(f, bins=10, range=(0, 1))
        for h, a, b in zip(hist, edges[:-1], edges[1:]):
            print(f"  {a:.1f}-{b:.1f} {h:6d} {'#' * round(40 * h / max(hist.max(), 1))}")

    print(f"\nWARNINGS: {len(warnings)}")
    for w in warnings:
        print("  ", w)
    print(f"ERRORS: {len(errors)}")
    for e in errors[:30]:
        print("  ", e)
    if len(errors) > 30:
        print(f"   ... {len(errors) - 30} more")
    print("RESULT:", "PASS" if not errors else "FAIL")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
