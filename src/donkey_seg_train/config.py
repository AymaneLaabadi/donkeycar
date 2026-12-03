"""train.yaml loading.

The defaults here (and in AugmentConfig) are the single source of truth; the YAML only overrides them.
An unknown key is an error, because a typo like `hflip_P` would otherwise be silently ignored.
Relative paths are resolved against the YAML file's folder, so commands work from any cwd.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import yaml

from .data.augment import AugmentConfig

DEFAULTS: dict = {
    "data": {
        "root": "generated_data_v2",       # output dir of donkey_seg_datagen
        "cache_dir": "cache",              # every prepared artefact lives here (safe to delete)
        # Held out of train BY CIRCUIT (no near-duplicate leakage): a list of circuit ids, or
        # "auto_per_surface" = the first train circuit of each surface family in plan.json order.
        "val_circuits": "auto_per_surface",
        "batch_size": 32,
        "num_workers": 4,
        "pin_memory": True,
        "persistent_workers": True,
        "seed": 0,                         # global seed (python, numpy, torch, shuffle order)
        # Extra TRAINING sources with the teacher layout (<root>/<split>/<circuit_id>/{images,masks,meta.jsonl,
        # summary.json}, no plan.json), e.g. {root: teacher_data, split: wander, every: 1}. `every`: keep every
        # N-th frame. Frames of the val circuits are always dropped (no leakage); val / test / eval are unchanged.
        "extra_train": [],
        # Balanced dataset manifest (python -m donkey_seg_datagen.balanced -> datasets/<name>/manifest.json). When set,
        # train = its train frames, val = its val frames (by track, every cell / surface equal); val_circuits and
        # extra_train are then ignored. test / eval (the 4 existing scenes) are unchanged.
        "manifest": None,
    },
    "train": {
        "epochs": 30,
        "lr": 1e-3,                        # peak LR, reached at the end of warmup
        "weight_decay": 1e-4,              # AdamW (decoupled)
        "warmup_epochs": 1,                # linear warmup, then cosine decay to 0
        "model": "small_unet",             # or "unet_resnet34" (ImageNet encoder, segmentation_models_pytorch)
        "model_base": 16,                  # SmallUNet width
        "encoder_lr_scale": 0.1,           # pretrained encoder LR = lr * this (ignored by small_unet)
        "out_dir": "runs",
    },
    "textures": {                          # Step 2: bank of background noise textures
        "count": 128,
        "size": [240, 320],                # h, w; larger than a frame so random crops differ
        "seed": 1234,
    },
    "materialize": {                       # Step 3 (optional): augmented copies written to disk
        "copies": 0,                       # 0 = augment online (recommended)
        "seed": 0,
    },
    "augment": asdict(AugmentConfig()),
}

_PATH_KEYS = (("data", "root"), ("data", "cache_dir"), ("train", "out_dir"))


def _merge(base: dict, over: dict, where: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k not in base:
            raise KeyError(f"unknown config key '{where}{k}' (known: {', '.join(base)})")
        if isinstance(base[k], dict) and isinstance(v, dict):
            out[k] = _merge(base[k], v, f"{where}{k}.")
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = "train.yaml") -> dict:
    """Defaults merged with the YAML (if it exists). Paths are made absolute."""
    user, base_dir = {}, Path.cwd()
    if path is not None and Path(path).exists():
        path = Path(path).resolve()
        user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        base_dir = path.parent
    cfg = _merge(DEFAULTS, user)
    for sec, key in _PATH_KEYS:
        p = Path(cfg[sec][key])
        cfg[sec][key] = str(p if p.is_absolute() else (base_dir / p).resolve())
    extra = []
    for k, e in enumerate(cfg["data"]["extra_train"] or []):
        unknown = set(e) - {"root", "split", "every"}
        if unknown or "root" not in e or "split" not in e:
            raise KeyError(f"data.extra_train[{k}] needs root + split (+ every), got {sorted(e)}")
        p = Path(e["root"])
        extra.append({"root": str(p if p.is_absolute() else (base_dir / p).resolve()), "split": str(e["split"]),
                      "every": int(e.get("every", 1))})
    cfg["data"]["extra_train"] = extra
    if cfg["data"]["manifest"]:
        p = Path(cfg["data"]["manifest"])
        cfg["data"]["manifest"] = str(p if p.is_absolute() else (base_dir / p).resolve())
    AugmentConfig.from_dict(cfg["augment"])  # validate early, not inside a worker
    return cfg
