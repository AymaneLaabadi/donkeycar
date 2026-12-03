"""Evaluate a trained run. The logic lives here; notebooks/01_evaluate_model.ipynb only calls it and plots.

    model, ckpt = load_model("runs/<run>")
    ds = build_datasets(ckpt["cfg"], return_meta=True)
    res = predict(model, ds["val"])        # per-frame confusion counts + circuit id, surface, scene
    metrics(res)                           # IoU, Dice, precision, recall, accuracy over the whole set
    per_group(res, "surface")              # the same per surface family (test) / per "scene" (eval)

    python -m donkey_seg_train.evaluate --run runs/<run>      # report: every split, per surface, per scene

Splits: val (held-out train circuits), test (unseen generated tracks), eval (the existing scenes, never
trained on). seen_in_train is always false since generated_data_v2; the column is kept for old data.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import IGNORE_INDEX
from .model import build_model


def read_log(run_dir: str | Path) -> dict[str, np.ndarray]:
    """log.csv as {column: float array}."""
    with open(Path(run_dir) / "log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]} if rows else {}


def load_model(run_dir: str | Path, which: str = "best.pt", device: str | torch.device = "cpu"):
    """The model of a run in eval mode, plus its checkpoint dict (holds cfg, epoch, val_iou)."""
    ckpt = torch.load(Path(run_dir) / which, map_location=device)
    model = build_model(ckpt["cfg"]["train"], pretrained=False).to(device)   # weights come from the checkpoint
    model.load_state_dict(ckpt["model"])
    return model.eval(), ckpt


@torch.no_grad()
def predict(model, dataset, batch_size: int = 64, threshold: float = 0.5) -> dict[str, np.ndarray]:
    """Per-frame pixel counts tp/fp/fn/tn (ignored pixels excluded) for a dataset built with return_meta=True."""
    device = next(model.parameters()).device
    logit_thr = float(np.log(threshold / (1 - threshold)))       # sigmoid(x) > t  <=>  x > logit(t)
    out = {k: [] for k in ("tp", "fp", "fn", "tn", "circuit_id", "seen_in_train", "surface", "scene", "cell")}
    for img, mask, meta in DataLoader(dataset, batch_size=batch_size, num_workers=0):
        pred = model(img.to(device))[:, 0] > logit_thr
        mask = mask.to(device)
        road, bg = mask == 1, mask == 0                              # IGNORE_INDEX is neither
        for k, v in (("tp", pred & road), ("fp", pred & bg), ("fn", ~pred & road), ("tn", ~pred & bg)):
            out[k].append(v.sum((1, 2)).cpu().numpy())
        out["circuit_id"] += list(meta["circuit_id"])
        out["seen_in_train"].append(meta["seen_in_train"].numpy())
        for k in ("surface", "scene", "cell"):    # "" in caches built before these fields existed
            out[k] += list(meta[k]) if k in meta else [""] * len(img)
    res = {k: np.array(v) if k in ("circuit_id", "surface", "scene", "cell") else np.concatenate(v)
           for k, v in out.items()}
    denom = res["tp"] + res["fp"] + res["fn"]
    res["iou"] = np.where(denom > 0, res["tp"] / np.maximum(denom, 1), 1.0)   # no road and none predicted = perfect
    return res


def metrics(res: dict, select: np.ndarray | None = None) -> dict[str, float]:
    """Metrics over all pixels of the (selected) frames, i.e. a frame with more road counts more."""
    s = slice(None) if select is None else select
    tp, fp, fn, tn = (float(res[k][s].sum()) for k in ("tp", "fp", "fn", "tn"))
    return {
        "iou": tp / max(tp + fp + fn, 1),
        "dice": 2 * tp / max(2 * tp + fp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        "frames": int(np.size(res["tp"][s])),
    }


def per_circuit(res: dict) -> dict[str, dict]:
    """metrics() for every circuit, plus whether that track was seen in training (test split only)."""
    out = {}
    for c in np.unique(res["circuit_id"]):
        sel = res["circuit_id"] == c
        out[str(c)] = {**metrics(res, sel), "seen_in_train": bool(res["seen_in_train"][sel].any())}
    return out


def per_group(res: dict, key: str) -> dict[str, dict]:
    """metrics() per value of a per-frame key: "surface" (generated splits), "scene" (eval), "circuit_id"."""
    return {str(v): metrics(res, res[key] == v) for v in np.unique(res[key])}


def report(model, datasets: dict, splits=("val", "test", "eval"), log=print) -> dict[str, dict]:
    """Overall metrics per split, per surface family for generated splits, per scene for eval."""
    out = {}
    for split in splits:
        if split not in datasets:
            continue
        res = predict(model, datasets[split])
        out[split] = {"all": metrics(res)}
        keys = ["scene"] if split == "eval" else ["surface", "cell"]   # cell: balanced-dataset scenario
        log(f"\n{split:5s} {_fmt(out[split]['all'])}")
        for key in keys:
            if (res[key] != "").any():
                out[split][f"by_{key}"] = per_group(res, key)
            for v, m in out[split].get(f"by_{key}", {}).items():
                log(f"   {key:7s} {v or '?':18s} {_fmt(m)}")
    return out


def _fmt(m: dict) -> str:
    return (f"iou {m['iou']:.4f}  dice {m['dice']:.4f}  precision {m['precision']:.4f}  recall {m['recall']:.4f}"
            f"  frames {m['frames']}")


@torch.no_grad()
def predict_frames(model, dataset, indices) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(image HxWx3, mask HxW, road probability HxW) for a few frames, for plotting."""
    device = next(model.parameters()).device
    frames = []
    for i in indices:
        img, mask, _ = dataset[int(i)]
        prob = torch.sigmoid(model(img[None].to(device)))[0, 0].cpu().numpy()
        frames.append((img.permute(1, 2, 0).numpy(), mask.numpy(), prob))
    return frames


def main(argv=None) -> None:
    import json

    from .config import load_config
    from .data import build_datasets

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--config", default="train.yaml", help="data to evaluate on (default: the current train.yaml)")
    ap.add_argument("--run-data", action="store_true", help="use the data config saved in the run instead")
    a = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(a.run, a.checkpoint, device)
    cfg = ckpt["cfg"] if a.run_data else load_config(a.config)
    print(f"{a.run.name}/{a.checkpoint} (epoch {ckpt['epoch']}) on {cfg['data']['root']}")
    out = report(model, build_datasets(cfg, return_meta=True))
    p = a.run / "eval_report.json"
    p.write_text(json.dumps({"checkpoint": a.checkpoint, "epoch": ckpt["epoch"], "data": cfg["data"]["root"], **out},
                            indent=1), encoding="utf-8")
    print(f"\nwrote {p}")


__all__ = ["IGNORE_INDEX", "read_log", "load_model", "predict", "metrics", "per_circuit", "per_group", "report",
           "predict_frames"]


if __name__ == "__main__":
    main()
