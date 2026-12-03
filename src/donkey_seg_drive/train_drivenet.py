"""Train / evaluate DriveNet (frozen SegNet mask -> steering + road state).

    python -m donkey_seg_drive.train_drivenet                       # -> runs_drive/<time>_drivenet_pred_k1/
    python -m donkey_seg_drive.train_drivenet --input gt            # ablation: the sim's ground-truth mask
    python -m donkey_seg_drive.train_drivenet --stack 3             # 3 stacked masks
    python -m donkey_seg_drive.train_drivenet --eval runs_drive/<run>   # re-evaluate a run (val split)

Split by circuit (consecutive frames are near-duplicates): `drivenet.val_circuits` (default: the first circuit of
each surface family in recording order, 5 x 1200 frames). Loss = steer_loss_weight * MSE(steering) + class-weighted
cross-entropy(state); the class weights are inverse frequency on the train circuits (mean 1, capped). AdamW,
linear warm-up then cosine decay. The best epoch (lowest val loss) is kept.

Evaluation (val, no augmentation): steering MAE / RMSE overall and per state, state accuracy, balanced accuracy,
macro-F1, confusion matrix, per-surface numbers -> <run>/eval.json, confusion.png, curves.png.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import load_config
from .drive_data import DriveCache, DriveFrames, build_cache, make_augment
from .drivenet import FrozenSeg, build_drivenet
from .states import STATES


def auto_val(teacher_root: Path, names: list[str]) -> list[str]:
    """First circuit of each surface in recording order (summary.json time), among the circuits of teacher_root
    (the FIRST of drivenet.splits: validation stays on the same circuits when more splits are added)."""
    items = []
    for c in names:
        if not (teacher_root / c / "summary.json").exists():
            continue
        first = json.loads((teacher_root / c / "meta.jsonl").open(encoding="utf-8").readline())
        items.append((first["wall_time"], c, first["track"]["surface"]))
    seen, out = set(), []
    for _, c, surf in sorted(items):
        if surf not in seen:
            seen.add(surf)
            out.append(c)
    return out


def class_weights(counts: np.ndarray, cap: float) -> np.ndarray:
    w = counts.sum() / np.maximum(counts, 1) / len(counts)
    w = np.minimum(w / w.mean(), cap)
    return w / w.mean()


def lr_at(epoch_f: float, cfg: dict) -> float:
    wu, ep = cfg["warmup_epochs"], cfg["epochs"]
    if epoch_f < wu:
        return cfg["lr"] * max(epoch_f / wu, 0.02)
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * min((epoch_f - wu) / max(ep - wu, 1e-9), 1.0)))


def masks_of(batch: dict, seg: FrozenSeg | None, device) -> torch.Tensor:
    if seg is None:
        return batch["gt_mask"].to(device, non_blocking=True)
    return seg(batch["image"].to(device, non_blocking=True))


@torch.no_grad()
def predict(net, seg, loader, device, limit: int | None = None) -> dict[str, np.ndarray]:
    net.eval()
    out = {"steer": [], "logits": [], "index": []}
    for b, batch in enumerate(loader):
        if limit and b >= limit:
            break
        m = masks_of(batch, seg, device)
        s, lg = net(m, batch["speed"].to(device))
        out["steer"].append(s.float().cpu().numpy())
        out["logits"].append(lg.float().cpu().numpy())
        out["index"].append(batch["index"].numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def metrics(pred: dict, lab: dict, w: np.ndarray, steer_w: float, surfaces: list[str]) -> dict:
    i = pred["index"]
    y_s, y_c = lab["steering"][i], lab["state"][i]
    p_s, lg = pred["steer"], pred["logits"]
    p_c = lg.argmax(1)
    n = len(STATES)
    lg_t = torch.from_numpy(lg)
    ce = float(F.cross_entropy(lg_t, torch.from_numpy(y_c), weight=torch.tensor(w, dtype=torch.float32)))
    mse = float(np.mean((p_s - y_s) ** 2))
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_c, p_c), 1)
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    present = cm.sum(1) > 0
    res = {"loss": steer_w * mse + ce, "steer_mse": mse, "steer_mae": float(np.mean(np.abs(p_s - y_s))),
           "steer_rmse": math.sqrt(mse), "state_ce": ce, "state_acc": float((p_c == y_c).mean()),
           "state_bal_acc": float(rec[present].mean()), "state_macro_f1": float(f1[present].mean()),
           "per_state": {STATES[k]: {"n": int(cm[k].sum()), "recall": round(float(rec[k]), 4),
                                     "precision": round(float(prec[k]), 4), "f1": round(float(f1[k]), 4),
                                     "steer_mae": round(float(np.mean(np.abs(p_s - y_s)[y_c == k])), 4)
                                     if (y_c == k).any() else None} for k in range(n)},
           "confusion": cm.tolist()}
    surf = lab["surface"][i]
    res["per_surface"] = {surfaces[s]: {"n": int((surf == s).sum()),
                                        "steer_mae": round(float(np.mean(np.abs(p_s - y_s)[surf == s])), 4),
                                        "state_acc": round(float((p_c == y_c)[surf == s].mean()), 4)}
                          for s in np.unique(surf)}
    return res


def plots(run: Path, log_rows: list[dict], ev: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if log_rows:
        ep = [r["epoch"] for r in log_rows]
        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        axs[0].plot(ep, [r["train_loss"] for r in log_rows], label="train")
        axs[0].plot(ep, [r["val_loss"] for r in log_rows], label="val")
        axs[0].set_title("loss")
        axs[1].plot(ep, [r["val_steer_mae"] for r in log_rows])
        axs[1].set_title("val steering MAE")
        axs[2].plot(ep, [r["val_state_acc"] for r in log_rows], label="accuracy")
        axs[2].plot(ep, [r["val_state_macro_f1"] for r in log_rows], label="macro-F1")
        axs[2].set_title("val road state")
        for a in axs:
            a.grid(alpha=0.3)
            a.set_xlabel("epoch")
        axs[0].legend()
        axs[2].legend()
        fig.tight_layout()
        fig.savefig(run / "curves.png", dpi=110)
        plt.close(fig)
    cm = np.array(ev["confusion"], dtype=float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for a in range(len(STATES)):
        for b in range(len(STATES)):
            ax.text(b, a, f"{100 * cmn[a, b]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if cmn[a, b] > 0.5 else "black")
    ax.set_xticks(range(len(STATES)), STATES, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(STATES)), STATES, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (teacher)")
    ax.set_title(f"val road state, % of true row (acc {100 * ev['state_acc']:.1f} %, macro-F1 "
                 f"{ev['state_macro_f1']:.3f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(run / "confusion.png", dpi=110)
    plt.close(fig)


def evaluate_run(run: Path, cfg: dict, device, log=print) -> dict:
    ck = torch.load(run / "best.pt", map_location=device)
    dc = ck["cfg"]
    cache = DriveCache(ck["cache"])
    net = build_drivenet(dc, len(STATES), tuple(cache.info["size"])).to(device)
    net.load_state_dict(ck["model"])
    seg = FrozenSeg(dc["segnet_run"], dc["segnet_checkpoint"], device) if dc["input"] == "pred" else None
    val_idx = cache.indices(ck["val_circuits"])
    dl = DataLoader(DriveFrames(cache, val_idx, None, dc["stack"]), batch_size=dc["batch_size"], shuffle=False,
                    num_workers=dc["num_workers"], persistent_workers=False)
    pred = predict(net, seg, dl, device)
    ev = metrics(pred, cache.lab, np.array(ck["class_weights"]), dc["steer_loss_weight"], cache.info["surfaces"])
    ev.update(epoch=ck["epoch"], val_circuits=ck["val_circuits"], input=dc["input"], stack=dc["stack"])
    (run / "eval.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")
    log_rows = list(csv.DictReader((run / "log.csv").open())) if (run / "log.csv").exists() else []
    log_rows = [{k: float(v) for k, v in r.items()} for r in log_rows]
    plots(run, log_rows, ev)
    log(f"val ({len(val_idx)} frames, epoch {ck['epoch']}): steering MAE {ev['steer_mae']:.4f} RMSE "
        f"{ev['steer_rmse']:.4f} | state acc {100 * ev['state_acc']:.1f} %, balanced {100 * ev['state_bal_acc']:.1f} %,"
        f" macro-F1 {ev['state_macro_f1']:.3f}")
    for k, v in ev["per_state"].items():
        log(f"  {k:>14} n {v['n']:5d}  recall {v['recall']:.2f}  precision {v['precision']:.2f}  "
            f"steer MAE {v['steer_mae']}")
    for k, v in ev["per_surface"].items():
        log(f"  {k:>14} n {v['n']:5d}  steer MAE {v['steer_mae']:.4f}  state acc {v['state_acc']:.3f}")
    log(f"-> {run / 'eval.json'}, confusion.png, curves.png")
    return ev


def train(cfg: dict, args, device) -> Path:
    dc = cfg["drivenet"]
    torch.manual_seed(dc["seed"])
    np.random.seed(dc["seed"])
    if dc.get("manifest"):
        # balanced dataset: the train / val TRACKS of its driving cells, all frames (same val tracks as the seg model)
        from donkey_seg_datagen.balanced import drive_tracks
        man = json.loads(Path(dc["manifest"]).read_text(encoding="utf-8"))
        tr_t, va_t = drive_tracks(man, "train"), drive_tracks(man, "val")
        dirs = [Path(t["root"]) / t["split"] / t["circuit"] for t in tr_t + va_t]
        cache = DriveCache(build_cache([], Path(dc["cache_dir"]) / f"manifest_{man['name']}", dirs=dirs,
                                       max_frames=dc["max_frames_per_track"]))
        val = [t["circuit"] for t in va_t]
    else:
        splits = list(dc["splits"])
        roots = [Path(cfg["teacher"]["out_dir"]) / s for s in splits]
        cache = DriveCache(build_cache(roots, Path(dc["cache_dir"]) / "+".join(splits)))
        names = cache.info["circuits"]
        val = auto_val(roots[0], names) if dc["val_circuits"] == "auto_per_surface" else list(dc["val_circuits"])
    tr_idx, va_idx = cache.indices(exclude=val), cache.indices(val)
    counts = np.bincount(cache.lab["state"][tr_idx], minlength=len(STATES))
    w = class_weights(counts, dc["class_weight_cap"])
    seg = FrozenSeg(dc["segnet_run"], dc["segnet_checkpoint"], device) if dc["input"] == "pred" else None
    net = build_drivenet(dc, len(STATES), tuple(cache.info["size"])).to(device)
    n_par = sum(p.numel() for p in net.parameters())
    name = f"{time.strftime('%Y%m%d-%H%M%S')}_drivenet_{dc['input']}_k{dc['stack']}"
    run = Path(dc["out_dir"]) / name
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"drivenet": dc, "val_circuits": val, "class_weights": w.tolist(),
                                                 "train_frames": int(len(tr_idx)), "val_frames": int(len(va_idx)),
                                                 "segnet": seg.info if seg else None, "cache": str(cache.root),
                                                 "cache_info": cache.info}, indent=1), encoding="utf-8")
    print(f"run {run}\n  train {len(tr_idx)} frames / val {len(va_idx)} frames ({val})\n  input {dc['input']}"
          f"{' (' + Path(dc['segnet_run']).name + ', frozen)' if seg else ''}, stack {dc['stack']}, DriveNet "
          f"{n_par / 1e6:.2f} M params\n  class weights {dict(zip(STATES, np.round(w, 2).tolist()))}")
    aug = make_augment(dc["augment"], dc["textures"]) if not args.no_augment else None
    kw = dict(batch_size=dc["batch_size"], num_workers=dc["num_workers"], pin_memory=device.type == "cuda",
              persistent_workers=dc["num_workers"] > 0)
    dl_tr = DataLoader(DriveFrames(cache, tr_idx, aug, dc["stack"]), shuffle=True, drop_last=True, **kw)
    dl_va = DataLoader(DriveFrames(cache, va_idx, None, dc["stack"]), shuffle=False, **kw)
    opt = torch.optim.AdamW(net.parameters(), lr=dc["lr"], weight_decay=dc["weight_decay"])
    wt = torch.tensor(w, dtype=torch.float32, device=device)
    best, log_rows = float("inf"), []
    n_b = len(dl_tr) if not args.limit_batches else min(args.limit_batches, len(dl_tr))
    for ep in range(1, dc["epochs"] + 1):
        net.train()
        t0, tot, k = time.time(), 0.0, 0
        for b, batch in enumerate(dl_tr):
            if b >= n_b:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(ep - 1 + b / n_b, dc)
            m = masks_of(batch, seg, device)
            s, lg = net(m, batch["speed"].to(device))
            loss = dc["steer_loss_weight"] * F.mse_loss(s, batch["steering"].to(device)) + \
                F.cross_entropy(lg, batch["state"].to(device), weight=wt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            k += 1
        pred = predict(net, seg, dl_va, device, args.limit_batches)
        ev = metrics(pred, cache.lab, w, dc["steer_loss_weight"], cache.info["surfaces"])
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "train_loss": tot / max(k, 1), "val_loss": ev["loss"],
               "val_steer_mae": ev["steer_mae"], "val_state_acc": ev["state_acc"],
               "val_state_macro_f1": ev["state_macro_f1"], "time_s": round(time.time() - t0, 1)}
        log_rows.append(row)
        with open(run / "log.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            wr.writeheader()
            wr.writerows(log_rows)
        ck = {"model": net.state_dict(), "cfg": dc, "epoch": ep, "val_circuits": val, "class_weights": w.tolist(),
              "cache": str(cache.root), "states": list(STATES), "size": cache.info["size"], "val": {
                  k_: ev[k_] for k_ in ("loss", "steer_mae", "state_acc", "state_macro_f1")}}
        torch.save(ck, run / "last.pt")
        tag = ""
        if ev["loss"] < best:
            best = ev["loss"]
            torch.save(ck, run / "best.pt")
            tag = " *"
        print(f"epoch {ep:3d}/{dc['epochs']}  train {row['train_loss']:.4f}  val {ev['loss']:.4f}  steer MAE "
              f"{ev['steer_mae']:.4f}  state acc {100 * ev['state_acc']:.1f} %  macro-F1 {ev['state_macro_f1']:.3f}"
              f"  ({row['time_s']:.0f} s){tag}", flush=True)
    return run


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="drive.yaml")
    ap.add_argument("--splits", nargs="+", help="teacher splits (default drivenet.splits; validation: first one)")
    ap.add_argument("--input", choices=["pred", "gt"])
    ap.add_argument("--stack", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--limit-batches", type=int, help="smoke test: this many batches per epoch (train and val)")
    ap.add_argument("--eval", metavar="RUN", help="only evaluate this run's best.pt on its val circuits")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    dc = cfg["drivenet"]
    for k in ("input", "stack", "epochs", "batch_size", "num_workers", "splits"):
        if getattr(args, k) is not None:
            dc[k] = getattr(args, k)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(args.eval) if args.eval else train(cfg, args, device)
    evaluate_run(run, cfg, device)


if __name__ == "__main__":
    main()
