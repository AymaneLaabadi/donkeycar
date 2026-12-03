"""Balanced dataset: pick tracks and frames per scenario cell from the teacher recordings -> one manifest.

    python -m donkey_seg_datagen.balanced                      # dataset.yaml -> datasets/<name>/manifest.json
    python -m donkey_seg_datagen.balanced --check              # only report what is there / missing

Why: the recordings grew source by source (classic, wander, folded, ...), with very different amounts per scenario
and frame rates. The manifest fixes the composition explicitly:

  cell      = track type x scenario, e.g. classic_drive, folded_wander, wide_drive (dataset.yaml `cells`)
  per cell  = tracks_per_surface tracks of EACH surface family (asphalt, carpet, concrete, dirt, sand)
  per track = frames_per_track frames, evenly spread over the whole recording (laps, perturbation recoveries)
  split     = BY TRACK: val_per_surface tracks of each surface of each cell are validation, the rest train

So every cell, and every surface inside a cell, weighs the same, and no validation track is ever seen in training.

Scene cells (hand-recorded existing scenes, e.g. roboracingleague_1 + circuit_launch): {train: [split dirs],
val: [split dirs], frames_per_scene: {train: N, val: M}}. Every scene gets N train frames from the train session(s)
and M val frames from a SEPARATE val session (there are too few scenes to split by track), evenly spread.
Track choice is deterministic (dataset `seed`): rerunning gives the same manifest while the recordings are the same.

Manifest: {name, config, complete, cells: {cell: {train: [track], val: [track]}}, totals}, a track =
{root, split, circuit, seed, surface, frames_total, frames: [frame numbers]}. Consumers:
  * segmentation training (train.yaml data.manifest): the listed frames;
  * DriveNet / LSTM: the train / val TRACKS of the *_drive cells, all frames (sequences need the full rate).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import yaml

from .tracks import SURFACES

DEFAULTS = {"name": "balanced_v1", "out_dir": "datasets", "frames_per_track": 167, "tracks_per_surface": 20,
            "val_per_surface": 4, "seed": 0, "surfaces": list(SURFACES), "cells": {}}


def _resolve_cell(base: Path, cell: str, v):
    if isinstance(v, list):                                    # generated cell: teacher split dirs
        return [str((base / x).resolve()) for x in v]
    if isinstance(v, dict):                                    # scene cell
        unknown = set(v) - {"train", "val", "frames_per_scene"}
        if unknown or not {"train", "val", "frames_per_scene"} <= set(v):
            raise SystemExit(f"scene cell {cell} needs exactly train, val, frames_per_scene (got {sorted(v)})")
        return {"train": [str((base / x).resolve()) for x in v["train"]],
                "val": [str((base / x).resolve()) for x in v["val"]],
                "frames_per_scene": {"train": int(v["frames_per_scene"]["train"]),
                                     "val": int(v["frames_per_scene"]["val"])}}
    raise SystemExit(f"cell {cell}: a list of teacher split dirs or a scene-cell mapping")


def load_spec(path: str | Path) -> dict:
    path = Path(path).resolve()
    user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = set(user) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"{path}: unknown keys {sorted(unknown)} (known: {sorted(DEFAULTS)})")
    spec = dict(DEFAULTS, **user)
    base = path.parent
    spec["out_dir"] = str((base / spec["out_dir"]).resolve())
    spec["cells"] = {c: _resolve_cell(base, c, v) for c, v in spec["cells"].items()}
    if not spec["cells"]:
        raise SystemExit(f"{path}: no cells")
    if spec["val_per_surface"] >= spec["tracks_per_surface"]:
        raise SystemExit("val_per_surface must be < tracks_per_surface")
    return spec


def recorded_tracks(src: str) -> list[dict]:
    """Finished teacher circuits of one split dir (summary.json, not SKIPPED, at least one frame)."""
    out, base = [], Path(src)
    if not base.exists():
        return out
    for d in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.endswith(".partial")):
        if not (d / "summary.json").exists() or (d / "SKIPPED.json").exists():
            continue
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        meta = d / "meta.jsonl"
        n = sum(1 for _ in meta.open(encoding="utf-8")) if meta.exists() else 0
        if not n:
            continue
        first = json.loads(meta.open(encoding="utf-8").readline())
        out.append({"root": str(base.parent), "split": base.name, "circuit": d.name, "seed": summ.get("seed"),
                    "surface": first["track"]["surface"], "mode": summ.get("mode", "drive"), "frames_total": n})
    return out


def recorded_scenes(src: str) -> list[dict]:
    """Hand-recorded existing scenes of one datagen split dir (<split>/<scene>/meta.jsonl, collector layout)."""
    out, base = [], Path(src)
    if not base.exists():
        return out
    for d in sorted(p for p in base.iterdir() if p.is_dir() and (p / "meta.jsonl").exists()):
        n = sum(1 for l in (d / "meta.jsonl").open(encoding="utf-8") if l.strip())
        if n:
            out.append({"root": str(base.parent), "split": base.name, "circuit": d.name, "seed": None,
                        "surface": "", "scene": d.name, "mode": "manual", "frames_total": n})
    return out


def spread(n: int, k: int) -> list[int]:
    """k frame numbers evenly over 0..n-1 (all of them if n <= k)."""
    if n <= k:
        return list(range(n))
    return sorted(set(int(round(x)) for x in np.linspace(0, n - 1, k)))


def build(spec: dict) -> dict:
    surfaces = spec["surfaces"]
    tps, vps, fpt = spec["tracks_per_surface"], spec["val_per_surface"], spec["frames_per_track"]
    cells, short, complete = {}, {}, True
    for cell, srcs in spec["cells"].items():
        if isinstance(srcs, dict):                             # scene cell: train / val from separate sessions
            parts = {}
            for part in ("train", "val"):
                k = srcs["frames_per_scene"][part]
                found = [t for d in srcs[part] for t in recorded_scenes(d)]
                parts[part] = [dict(t, cell=cell, frames=spread(t["frames_total"], k)) for t in found]
                for t in found:
                    if t["frames_total"] < k:
                        short.setdefault(cell, {})[f"{t['scene']} {part}"] = f"{k - t['frames_total']} frames"
                        complete = False
            scenes = sorted({t["scene"] for p_ in parts.values() for t in p_})
            want = sorted({t["scene"] for d in srcs["train"] for t in recorded_scenes(d)} |
                          {t["scene"] for d in srcs["val"] for t in recorded_scenes(d)})
            for part in ("train", "val"):
                have = {t["scene"] for t in parts[part]}
                if not parts[part] or have != set(want):
                    short.setdefault(cell, {})[part] = "scenes not recorded: " + (
                        ", ".join(sorted(set(want) - have)) if want and have != set(want) else "all")
                    complete = False
            cells[cell] = {"mode": "manual", "sources": srcs, "available": len(scenes),
                           "train": parts["train"], "val": parts["val"]}
            continue
        tracks = [t for s in srcs for t in recorded_tracks(s)]
        modes = {t["mode"] for t in tracks}
        if len(modes) > 1:
            raise SystemExit(f"cell {cell}: mixes recording modes {sorted(modes)} ({srcs})")
        ids = [t["circuit"] for t in tracks]
        if len(set(ids)) != len(ids):
            raise SystemExit(f"cell {cell}: the same circuit id appears in two sources")
        rng = random.Random(f"{spec['seed']}:{cell}")
        train, val = [], []
        for surf in surfaces:
            pool = sorted((t for t in tracks if t["surface"] == surf), key=lambda t: t["circuit"])
            rng.shuffle(pool)
            pick = pool[:tps]
            if len(pick) < tps:
                short.setdefault(cell, {})[surf] = tps - len(pick)
                complete = False
            for k, t in enumerate(pick):
                t = dict(t, cell=cell, frames=spread(t["frames_total"], fpt))
                (val if k < vps else train).append(t)
        cells[cell] = {"mode": modes.pop() if modes else None, "sources": srcs, "available": len(tracks),
                       "train": train, "val": val}
    totals = {part: sum(len(t["frames"]) for c in cells.values() for t in c[part]) for part in ("train", "val")}
    return {"name": spec["name"], "created": time.strftime("%Y-%m-%d %H:%M:%S"), "complete": complete,
            "shortfall": short, "config": spec, "cells": cells, "totals": totals}


def manifest_rows(manifest: dict, part: str) -> list[dict]:
    """Meta rows (with image_path / mask_path / cell) of every listed frame of `part` (train | val)."""
    out = []
    for cell, c in manifest["cells"].items():
        for t in c[part]:
            d = Path(t["root"]) / t["split"] / t["circuit"]
            rows = [json.loads(l) for l in (d / "meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            for f in t["frames"]:
                r = rows[f]
                out.append(dict(r, cell=cell, image_path=str(d / r["image_file"]), mask_path=str(d / r["mask_file"])))
    return out


def manifest_fingerprint(manifest: dict, part: str) -> str:
    h = hashlib.sha1(part.encode())
    for c in manifest["cells"].values():
        for t in c[part]:
            h.update(f"{t['split']}/{t['circuit']}:{','.join(map(str, t['frames']))}\n".encode())
    return h.hexdigest()


def drive_tracks(manifest: dict, part: str) -> list[dict]:
    """Train / val tracks of the driving cells (DriveNet, LSTM: all frames of these recordings)."""
    return [t for c in manifest["cells"].values() if c["mode"] == "drive" for t in c[part]]


def report(m: dict) -> None:
    spec = m["config"]
    print(f"{m['name']}: {spec['tracks_per_surface']} tracks / surface / cell ({spec['val_per_surface']} val), "
          f"{spec['frames_per_track']} frames / track")
    print(f"{'cell':>16} {'mode':>7} {'avail':>6} {'train tr':>8} {'val tr':>6} {'train fr':>9} {'val fr':>7}  missing tracks")
    for cell, c in m["cells"].items():
        tf = sum(len(t["frames"]) for t in c["train"])
        vf = sum(len(t["frames"]) for t in c["val"])
        miss = m["shortfall"].get(cell)
        print(f"{cell:>16} {str(c['mode']):>7} {c['available']:6d} {len(c['train']):8d} {len(c['val']):6d} {tf:9d} {vf:7d}  "
              + (", ".join(f"{s}: {n}" for s, n in miss.items()) if miss else "-"))
    print(f"{'TOTAL':>16} {'':>7} {'':>6} {'':>8} {'':>6} {m['totals']['train']:9d} {m['totals']['val']:7d}  "
          + ("complete" if m["complete"] else "INCOMPLETE: record the missing tracks (see data_generation_config.yaml)"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default="dataset.yaml")
    ap.add_argument("--check", action="store_true", help="report only, write nothing")
    ap.add_argument("--allow-incomplete", action="store_true", help="write the manifest even with missing tracks")
    args = ap.parse_args(argv)
    spec = load_spec(args.spec)
    m = build(spec)
    report(m)
    if args.check:
        return
    if not m["complete"] and not args.allow_incomplete:
        raise SystemExit("not written: tracks are missing (--allow-incomplete to write it anyway)")
    out = Path(spec["out_dir"]) / spec["name"] / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
