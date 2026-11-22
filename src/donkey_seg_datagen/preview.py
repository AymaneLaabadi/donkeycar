"""Preview grid of samples: RGB | overlay (green road, yellow outermost road pixels).

    python -m donkey_seg_datagen.preview --split train -n 16 --out preview_train.png
    python -m donkey_seg_datagen.preview --by surface -n 4      # one row per surface family + one per eval scene

--by surface picks n random frames per surface family (generated circuits, from the meta 'track' dict)
and n per eval scene, over every split (or the --split ones), to check the look variety at a glance.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

from .index import load_index, splits
from .masks import overlay
from .tracks import SURFACES, short_variant
from .verify import default_root


def tile(r: dict, scale: int, label: str) -> Image.Image:
    rgb = np.asarray(Image.open(r["image_path"]).convert("RGB"))
    m = np.asarray(Image.open(r["mask_path"]))
    pair = np.concatenate([rgb, np.full((rgb.shape[0], 2, 3), 255, np.uint8), overlay(rgb, m)], axis=1)
    im = Image.fromarray(pair).resize((pair.shape[1] * scale, pair.shape[0] * scale), Image.NEAREST)
    t = Image.new("RGB", (im.width, im.height + 18), (20, 20, 20))
    ImageDraw.Draw(t).text((4, 3), label, fill=(230, 230, 230))
    t.paste(im, (0, 18))
    return t


def label(r: dict) -> str:
    t = r.get("track") or {}
    if r.get("circuit_type") == "generated" and t.get("surface"):
        centre = t.get("centre_mode") if t.get("centre_mode") in (None, "none") else \
            f"{t['centre_mode']} {t.get('centre_color')}"
        return (f"{r['split']}/{r['circuit_id']} #{r['frame']} {short_variant(t['surface'], t.get('surface_variant'))}"
                f" edge {t.get('edge_color')} centre {centre} road={r['road_frac']:.2f}")
    return f"{r['split']}/{r['circuit_id']} #{r['frame']}  road={r['road_frac']:.2f}"


def grid(rows_of_tiles: list[list[Image.Image]], cols: int) -> Image.Image:
    tw, th, pad = rows_of_tiles[0][0].width, rows_of_tiles[0][0].height, 6
    g = Image.new("RGB", (cols * (tw + pad) + pad, len(rows_of_tiles) * (th + pad) + pad), (60, 60, 60))
    for i, row in enumerate(rows_of_tiles):
        for j, t in enumerate(row):
            g.paste(t, (pad + j * (tw + pad), pad + i * (th + pad)))
    return g


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="default: output.dir of ./data_generation_config.yaml")
    ap.add_argument("--split", action="append", help="split(s); required without --by")
    ap.add_argument("--by", choices=["surface"], help="n frames per surface family and per eval scene")
    ap.add_argument("-n", type=int, default=16, help="samples (with --by: per group)")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: preview_<split>.png / preview_by_surface.png")
    args = ap.parse_args(argv)
    root = args.root or default_root()
    rng = random.Random(args.seed)

    if args.by:
        groups: dict[str, list[dict]] = defaultdict(list)
        for s in args.split or splits(root):
            for r in load_index(root, s):
                t = r.get("track") or {}
                key = t.get("surface") if r.get("circuit_type") == "generated" else f"scene:{r['scene']}"
                groups[key or "?"].append(r)
        order = [s for s in SURFACES if s in groups] + sorted(k for k in groups if k not in SURFACES)
        if not order:
            print(f"no frames under {root}")
            return 2
        rows = []
        for k in order:
            pick = rng.sample(groups[k], min(args.n, len(groups[k])))
            rows.append([tile(r, args.scale, f"[{k}] " + label(r)) for r in pick])
            print(f"  {k:28s} {len(groups[k]):6d} frames, {len({r['circuit_id'] for r in groups[k]}):3d} circuits")
        out = args.out or "preview_by_surface.png"
        grid(rows, max(len(r) for r in rows)).save(out)
        print(f"wrote {out}: {len(rows)} groups x up to {args.n} samples")
        return 0

    if not args.split or len(args.split) != 1:
        ap.error("give one --split (or use --by surface)")
    split = args.split[0]
    idx = load_index(root, split)
    if not idx:
        print(f"no frames in {root}/{split}")
        return 2
    pick = rng.sample(idx, min(args.n, len(idx)))
    tiles = [tile(r, args.scale, label(r)) for r in pick]
    cols = min(args.cols, len(tiles))
    out = args.out or f"preview_{split}.png"
    grid([tiles[i:i + cols] for i in range(0, len(tiles), cols)], cols).save(out)
    print(f"wrote {out}: {len(tiles)} samples from {len({r['circuit_id'] for r in pick})} circuits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
