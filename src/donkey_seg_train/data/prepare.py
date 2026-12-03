"""Run every preparation step, in order. Each step is cached and skipped while its inputs are unchanged.

    python -m donkey_seg_train.data.prepare                 # uses ./train.yaml
    python -m donkey_seg_train.data.prepare --force         # rebuild everything
    python -m donkey_seg_train.data.prepare --only textures

    Step 1  cache         PNG -> uint8 .npy memmaps (every split with a plan.json: train, test, eval)
                          + slim meta (incl. surface / scene) + mean/std
    Step 2  textures      procedural noise bank for the background augmentation
    Step 3  materialize   (only if materialize.copies > 0) K augmented copies of the train circuits
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from donkey_seg_datagen.index import load_index, splits

from .cache import build_split_cache, read_rows
from .materialize import materialize_train
from .textures import ensure_texture_bank

STEPS = ("cache", "textures", "materialize")


def prepare(cfg: dict, force: bool = False, only: str | None = None, log=print) -> dict[str, Path]:
    d = cfg["data"]
    root, cache_dir = Path(d["root"]), Path(d["cache_dir"])
    paths: dict[str, Path] = {}

    def run(step: str) -> bool:
        return only is None or only == step

    # Step 1: every split with a plan.json (train first; eval = the existing scenes, evaluation only)
    manifest = bool(d.get("manifest"))
    if not manifest and not (root / "train" / "plan.json").exists():
        raise FileNotFoundError(
            f"no data.manifest in train.yaml and no train/plan.json under {root}: build the balanced dataset "
            "(python -m donkey_seg_datagen.balanced) and set data.manifest: datasets/balanced_v2/manifest.json")
    # with a manifest, train / val come from it (Step 1b); from the datagen splits only the test sets are cached
    todo = [s for s in ("test", "eval") if s in splits(root)] if manifest else         ["train"] + [s for s in splits(root) if s != "train"]
    for split in todo:
        if split != "train" and not load_index(root, split):
            # a plan with no manual frames, e.g. 'wander' (its plan lives here, its frames are teacher recordings,
            # added through data.extra_train)
            log(f"[cache] {split}: plan.json but no frames under {root / split}, skipped")
            continue
        paths[split] = build_split_cache(root, split, cache_dir, force and run("cache"), log=log)
    # Step 1b: balanced dataset manifest (train / val frames), or extra training sources
    if d.get("manifest"):
        import json as _json
        from donkey_seg_datagen.balanced import manifest_fingerprint, manifest_rows
        man = _json.loads(Path(d["manifest"]).read_text(encoding="utf-8"))
        for part in ("train", "val"):
            name = f"manifest_{man['name']}_{part}"
            paths[f"manifest_{part}"] = build_split_cache(
                root, part, cache_dir, force and run("cache"), log=log,
                rows_fp=(manifest_rows(man, part), manifest_fingerprint(man, part), name))
    for src in ([] if d.get("manifest") else d.get("extra_train") or []):
        p = build_split_cache(src["root"], src["split"], cache_dir, force and run("cache"), log=log,
                              every=src["every"])
        paths[p.name] = p

    # Step 2
    t = cfg["textures"]
    paths["textures"] = ensure_texture_bank(cache_dir, t["count"], t["size"], t["seed"],
                                            force and run("textures"), log=log)

    # Step 3
    m = cfg["materialize"]
    if int(m["copies"]) > 0:
        from .dataset import resolve_val_circuits, split_by_circuit
        val = resolve_val_circuits(cfg)
        train_idx, _ = split_by_circuit(read_rows(paths["train"]), val)
        paths["materialized"] = materialize_train(
            paths["train"], np.asarray(train_idx), cache_dir / f"train_aug{int(m['copies'])}",
            cfg["augment"], paths["textures"] / "textures.npy", int(m["copies"]), int(m["seed"]),
            val, force and run("materialize"), log=log)
    return paths


def main(argv=None) -> None:
    from ..config import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="train.yaml")
    ap.add_argument("--force", action="store_true", help="rebuild even if up to date")
    ap.add_argument("--only", choices=STEPS, help="with --force: rebuild only this step")
    a = ap.parse_args(argv)
    paths = prepare(load_config(a.config), force=a.force, only=a.only)
    for k, v in paths.items():
        print(f"  {k:<13} {v}")


if __name__ == "__main__":
    main()
