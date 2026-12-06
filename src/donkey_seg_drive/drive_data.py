"""Teacher recordings -> cached arrays -> PyTorch datasets for DriveNet (per frame) and the speed LSTM (sequences).

    python -m donkey_seg_drive.drive_data                        # drivenet.splits -> cache_drive/<a>+<b>/ (~1 min)
    python -m donkey_seg_drive.drive_data --splits train folded

Cache (`cache_drive/<split>/`, rebuilt when the recordings change):
    images.npy   (N, H, W, 3) uint8   verbatim RGB frames (memory-mapped when training)
    masks.npy    (N, H, W)    uint8   sim road mask {0,1} (ground truth: augmentation + the "gt" input ablation)
    labels.npz   per-frame arrays: steering, throttle, brake, state, v_target (teacher labels), speed (telemetry,
                 m/s), perturbed, circuit (index into info.circuits), episode, step, seq (sequence id: a new one at
                 every reset AND at every dropped-telemetry gap, so a sequence is evenly spaced in time), surface
    info.json    circuits, surfaces, states, fingerprint, frame counts

DriveFrames (one sample per frame): image (augmented), GT mask, steering, state, speed, [k previous frames for a
stack]. Augmentation = the segmentation training's appearance pipeline (colour, shadows, background textures,
noise, cutout) + horizontal flip (steering negated; the road states are direction-free). No shift/rotate/scale: a
moved image would need a different steering label. The appearance changes happen BEFORE the frozen SegNet, so
DriveNet learns on realistically imperfect masks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import load_config
from .states import STATES

LABEL_KEYS = ("steering", "throttle", "brake", "state", "v_target", "speed", "perturbed", "circuit", "episode",
              "step", "seq", "surface")


# ---------------------------------------------------------------------------- cache
def circuit_dirs(root: Path) -> list[Path]:
    """Finished DRIVING recordings (wander-mode circuits are segmentation data: their labels follow a deliberately
    wrong line, so they never go into DriveNet / LSTM training)."""
    out = []
    for p in sorted(root.iterdir()):
        if not p.is_dir() or p.name.endswith(".partial") or not (p / "summary.json").exists():
            continue
        if json.loads((p / "summary.json").read_text(encoding="utf-8")).get("mode", "drive") != "drive":
            continue
        out.append(p)
    return out


def fingerprint(dirs: list[Path]) -> str:
    h = hashlib.sha1()
    for d in dirs:
        st = (d / "meta.jsonl").stat()
        h.update(f"{d.name}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def build_cache(teacher_root, cache_root: Path, force: bool = False, log=print, dirs: list | None = None,
                max_frames: int | None = None) -> Path:
    """teacher_root: one teacher split dir, or a list of them (e.g. train + folded; circuit ids are seeds, unique).
    dirs: explicit circuit dirs instead (the driving tracks of a balanced-dataset manifest).
    max_frames: keep only the first N frames of each recording (equal weight per track, sequences stay contiguous)."""
    roots = [Path(r) for r in (teacher_root if isinstance(teacher_root, (list, tuple)) else [teacher_root])]
    dirs = [Path(d) for d in dirs] if dirs is not None else [d for r in roots for d in circuit_dirs(r)]
    if not dirs:
        raise SystemExit(f"no finished circuits in {[str(r) for r in roots]}")
    names = [d.name for d in dirs]
    if len(set(names)) != len(names):
        raise SystemExit("the same circuit id appears in two teacher splits")
    fp = fingerprint(dirs) + (f":max{max_frames}" if max_frames else "")
    info_p = cache_root / "info.json"
    if not force and info_p.exists() and json.loads(info_p.read_text())["fingerprint"] == fp:
        return cache_root
    rows_all, circuits, surfaces = [], [], []
    for ci, d in enumerate(dirs):
        rows = [json.loads(l) for l in (d / "meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if max_frames:
            rows = rows[:max_frames]
        circuits.append(d.name)
        for r in rows:
            r["_dir"], r["_ci"] = d, ci
            s = r["track"]["surface"]
            if s not in surfaces:
                surfaces.append(s)
        rows_all += rows
    n = len(rows_all)
    with Image.open(rows_all[0]["_dir"] / rows_all[0]["image_file"]) as im:
        w, h = im.size
    log(f"caching {n} frames of {len(dirs)} circuits ({w}x{h}) -> {cache_root}")
    tmp = cache_root.with_name(cache_root.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    imgs = np.lib.format.open_memmap(tmp / "images.npy", mode="w+", dtype=np.uint8, shape=(n, h, w, 3))
    masks = np.lib.format.open_memmap(tmp / "masks.npy", mode="w+", dtype=np.uint8, shape=(n, h, w))

    def load(i):
        r = rows_all[i]
        imgs[i] = np.asarray(Image.open(r["_dir"] / r["image_file"]).convert("RGB"))
        masks[i] = np.asarray(Image.open(r["_dir"] / r["mask_file"]))

    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        for k, _ in enumerate(ex.map(load, range(n))):
            if k and k % 10000 == 0:
                log(f"  {k}/{n} ({time.time() - t0:.0f} s)")
    imgs.flush()
    masks.flush()
    del imgs, masks
    seq = np.zeros(n, dtype=np.int64)
    s_id = 0
    for i in range(1, n):
        a, b = rows_all[i - 1], rows_all[i]
        if b["_ci"] != a["_ci"] or b["episode"] != a["episode"] or b["telemetry_seq"] - a["telemetry_seq"] != 1:
            s_id += 1
        seq[i] = s_id
    lab = {
        "steering": np.array([r["label"]["steering"] for r in rows_all], np.float32),
        "throttle": np.array([r["label"]["throttle"] for r in rows_all], np.float32),
        "brake": np.array([r["label"]["brake"] for r in rows_all], np.float32),
        "state": np.array([r["label"]["state"] for r in rows_all], np.int64),
        "v_target": np.array([r["label"]["v_target"] for r in rows_all], np.float32),
        "speed": np.array([r["telemetry"]["speed"] for r in rows_all], np.float32),
        "perturbed": np.array([r["perturb"]["steering"] != 0 for r in rows_all], bool),
        "circuit": np.array([r["_ci"] for r in rows_all], np.int64),
        "episode": np.array([r["episode"] for r in rows_all], np.int64),
        "step": np.array([r["step"] for r in rows_all], np.int64),
        "seq": seq,
        "surface": np.array([surfaces.index(r["track"]["surface"]) for r in rows_all], np.int64),
    }
    np.savez(tmp / "labels.npz", **lab)
    info = {"fingerprint": fp, "frames": n, "size": [h, w], "circuits": circuits, "surfaces": surfaces,
            "states": list(STATES), "sequences": int(s_id + 1), "source": [str(r) for r in roots],
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (tmp / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    if cache_root.exists():
        shutil.rmtree(cache_root)
    tmp.rename(cache_root)
    log(f"cache ready: {n} frames, {s_id + 1} sequences ({time.time() - t0:.0f} s)")
    return cache_root


class DriveCache:
    """Read-only view of a cache dir (memory maps opened lazily, so it pickles cheaply into workers)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.info = json.loads((self.root / "info.json").read_text(encoding="utf-8"))
        with np.load(self.root / "labels.npz") as z:
            self.lab = {k: z[k] for k in z.files}
        self._img = self._mask = None

    @property
    def images(self) -> np.ndarray:
        if self._img is None:
            self._img = np.load(self.root / "images.npy", mmap_mode="r")
        return self._img

    @property
    def masks(self) -> np.ndarray:
        if self._mask is None:
            self._mask = np.load(self.root / "masks.npy", mmap_mode="r")
        return self._mask

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_img"] = d["_mask"] = None
        return d

    def __len__(self) -> int:
        return int(self.info["frames"])

    def indices(self, circuits: list[str] | None = None, exclude: list[str] | None = None) -> np.ndarray:
        names = self.info["circuits"]
        keep = np.ones(len(names), bool)
        if circuits is not None:
            keep[:] = False
            keep[[names.index(c) for c in circuits]] = True
        if exclude:
            keep[[names.index(c) for c in exclude]] = False
        return np.flatnonzero(keep[self.lab["circuit"]])


# ---------------------------------------------------------------------------- per-frame dataset
def make_augment(aug_cfg: dict | None, textures: str | None):
    """SegAugment with the geometric warp disabled (hflip stays; the dataset negates the steering)."""
    from donkey_seg_train.data.augment import AugmentConfig, SegAugment
    d = dict(aug_cfg or {})
    d["affine_p"] = 0.0
    tex = textures if textures and Path(textures).exists() else None
    return SegAugment(AugmentConfig.from_dict(d), tex)


class DriveFrames(Dataset):
    """-> dict(image float k*3xHxW in [0,1] (k = stack, oldest first), gt_mask float kxHxW, steering, state,
    speed, index). The stack holds this frame and the k-1 frames before it in the same sequence (the first frame
    is repeated at a sequence start); all frames of a stack get the same augmentation draw (same flip)."""

    def __init__(self, cache: DriveCache, idx: np.ndarray, augment=None, stack: int = 1):
        self.c, self.idx, self.aug, self.stack = cache, np.asarray(idx), augment, int(stack)
        self.surfaces = cache.info["surfaces"]

    def __len__(self) -> int:
        return len(self.idx)

    def _frames(self, i: int) -> list[int]:
        seq = self.c.lab["seq"]
        out = [i]
        for _ in range(self.stack - 1):
            j = out[0] - 1
            out.insert(0, j if j >= 0 and seq[j] == seq[i] else out[0])
        return out

    def __getitem__(self, k: int) -> dict:
        i = int(self.idx[k])
        lab = self.c.lab
        frames = self._frames(i)
        surface = self.surfaces[int(lab["surface"][i])]
        imgs, masks, flip = [], [], False
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,))) if self.stack > 1 else None
        for j in frames:
            if self.aug is not None:
                if seed is not None:
                    torch.manual_seed(seed)              # same draw for every frame of a stack
                img, m, p = self.aug(self.c.images[j], self.c.masks[j], surface)
                flip = p["hflip"]
            else:
                img = torch.from_numpy(np.array(self.c.images[j])).permute(2, 0, 1).float().div_(255.0)
                m = torch.from_numpy(np.array(self.c.masks[j])).long()
            imgs.append(img)
            masks.append(m.float().clamp(0, 1))
        if seed is not None:
            torch.manual_seed(seed + 1)                  # move on from the shared draw
        steer = float(lab["steering"][i])
        return {"image": torch.cat(imgs, 0), "gt_mask": torch.stack(masks, 0),
                "steering": torch.tensor(-steer if flip else steer, dtype=torch.float32),
                "state": torch.tensor(int(lab["state"][i])), "speed": torch.tensor(float(lab["speed"][i])),
                "v_target": torch.tensor(float(lab["v_target"][i])), "index": torch.tensor(i)}


# ---------------------------------------------------------------------------- mask bank
# The appearance augmentation costs ~15 ms of CPU per frame (clutter ~10 ms), the frozen SegNet + DriveNet ~0.2 ms of
# GPU: drawing a new augmentation every epoch made DriveNet training ~90 % CPU-bound (GPU idle). Since SegNet is
# frozen, its masks are computed ONCE instead (`drivenet.mask_bank`):
#     <cache>/maskbank_<key>/clean.npy   (N, H, W) uint8   road probability x 255 of every frame, no augmentation
#                            aug.npy     (K, T, H, W)      K augmented draws of each of the T train frames
#                            train_idx.npy, info.json
# The augmented draws are made WITHOUT the horizontal flip, which is applied to the mask at training time (with the
# steering negated), so a frame still has 2 K appearances. key = cache + SegNet run (name, size, mtime) + augmentation
# settings + K: a new SegNet or new settings build a new bank (the previous banks of the cache are removed: they are
# ~15 GB and rebuilt on demand).

def limit_worker_threads() -> None:
    """One BLAS / OpenMP thread per DataLoader worker. Set in the parent before workers start (a spawned worker
    inherits the environment): each worker otherwise reserves per-thread OpenBLAS buffers for every core, and with
    many workers on Windows the commit charge runs out ("OpenBLAS error: Memory allocation still failed")."""
    import os
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")


def loader_workers(dc: dict, bank: bool) -> tuple[int, int]:
    """(train, val) DataLoader workers. With the mask bank a worker only slices memory maps: a few suffice (more
    processes only cost memory). Live pipeline: drivenet.num_workers for train (CPU augmentation)."""
    n = int(dc["num_workers"])
    tr = min(n, int(dc["mask_bank"].get("read_workers", 4))) if bank else n
    return tr, min(tr, 2)


def bank_key(cache: "DriveCache", dc: dict) -> str:
    from .drivenet import locate_run
    seg = locate_run(dc["segnet_run"], "runs") / dc["segnet_checkpoint"]
    st = seg.stat()
    h = hashlib.sha1(json.dumps({"cache": cache.info["fingerprint"], "seg": [seg.parent.name, st.st_size,
                                                                              int(st.st_mtime)],
                                 "augment": dc["augment"], "variants": dc["mask_bank"]["variants"],
                                 "textures": Path(dc["textures"]).name if dc["textures"] else None},
                                sort_keys=True, default=str).encode())
    return h.hexdigest()[:12]


def build_mask_bank(cache: "DriveCache", dc: dict, train_idx: np.ndarray, device, force: bool = False,
                    log=print) -> Path:
    """-> the bank dir (built if missing). train_idx: the frames that get augmented draws (the train circuits)."""
    import os

    from torch.utils.data import DataLoader

    from .drivenet import FrozenSeg

    out = cache.root / f"maskbank_{bank_key(cache, dc)}"
    if (out / "info.json").exists() and not force:
        return out
    mb = dc["mask_bank"]
    k_aug = int(mb["variants"])
    workers = int(mb["workers"]) or max(1, min(8, (os.cpu_count() or 2) - 1))
    limit_worker_threads()
    for old in cache.root.glob("maskbank_*"):
        if old != out and old.is_dir():
            log(f"[mask bank] removing the previous bank {old.name}")
            shutil.rmtree(old, ignore_errors=True)
    train_idx = np.sort(np.asarray(train_idx))
    n, (h, w) = len(cache), cache.info["size"]
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    seg = FrozenSeg(dc["segnet_run"], dc["segnet_checkpoint"], device)
    clean = np.lib.format.open_memmap(tmp / "clean.npy", mode="w+", dtype=np.uint8, shape=(n, h, w))
    aug = np.lib.format.open_memmap(tmp / "aug.npy", mode="w+", dtype=np.uint8, shape=(k_aug, len(train_idx), h, w))
    np.save(tmp / "train_idx.npy", train_idx)
    pos = np.full(n, -1, np.int64)
    pos[train_idx] = np.arange(len(train_idx))
    no_flip = make_augment(dict(dc["augment"], hflip_p=0.0), dc["textures"])
    t0 = time.time()
    passes = [("clean", None, np.arange(n))] + [(f"augmented {v + 1}/{k_aug}", v, train_idx) for v in range(k_aug)]
    for name, v, idx in passes:
        t1 = time.time()
        dl = DataLoader(DriveFrames(cache, idx, None if v is None else no_flip, 1), batch_size=int(mb["batch_size"]),
                        shuffle=False, num_workers=workers, pin_memory=device.type == "cuda",
                        generator=torch.Generator().manual_seed(1000 + (v or 0)))
        with torch.no_grad():
            for batch in dl:
                p = seg(batch["image"].to(device, non_blocking=True))[:, 0]
                q = (p * 255.0 + 0.5).clamp_(0, 255).to(torch.uint8).cpu().numpy()
                i = batch["index"].numpy()
                if v is None:
                    clean[i] = q
                else:
                    aug[v, pos[i]] = q
        log(f"[mask bank] {name}: {len(idx)} frames ({time.time() - t1:.0f} s)")
    clean.flush()
    aug.flush()
    del clean, aug
    info = {"key": out.name, "frames": n, "train_frames": int(len(train_idx)), "variants": k_aug,
            "segnet_run": Path(dc["segnet_run"]).name, "augment": dc["augment"],
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "build_s": round(time.time() - t0)}
    (tmp / "info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    tmp.rename(out)
    log(f"[mask bank] ready: {out} ({time.time() - t0:.0f} s)")
    return out


class MaskFrames(Dataset):
    """Like DriveFrames, but the SegNet masks come from a mask bank -> dict(mask float kxHxW in [0,1], steering,
    state, speed, index). train: a random augmented draw per sample (the same draw index for every frame of a stack)
    + horizontal flip with probability hflip_p (steering negated); variant: a fixed draw instead (no flip unless
    hflip_p). Otherwise the clean masks."""

    def __init__(self, cache: DriveCache, idx: np.ndarray, bank: str | Path, train: bool = False, stack: int = 1,
                 hflip_p: float = 0.5, variant: int | None = None):
        self.c, self.idx, self.bank, self.train, self.stack = cache, np.asarray(idx), Path(bank), train, int(stack)
        self.hflip_p, self.variant = float(hflip_p) if train else 0.0, variant
        info = json.loads((self.bank / "info.json").read_text(encoding="utf-8"))
        self.k = int(info["variants"])
        self.pos = np.full(len(cache), -1, np.int64)
        t = np.load(self.bank / "train_idx.npy")
        self.pos[t] = np.arange(len(t))
        if train and (self.k == 0 or (self.pos[self.idx] < 0).any()):
            raise ValueError("augmented masks requested for frames that have none (val circuits, or variants: 0)")
        self._clean = self._aug = None

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_clean"] = d["_aug"] = None
        return d

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int) -> dict:
        if self._clean is None:
            self._clean = np.load(self.bank / "clean.npy", mmap_mode="r")
            self._aug = np.load(self.bank / "aug.npy", mmap_mode="r")
        i = int(self.idx[k])
        lab = self.c.lab
        seq = lab["seq"]
        frames = [i]
        for _ in range(self.stack - 1):
            j = frames[0] - 1
            frames.insert(0, j if j >= 0 and seq[j] == seq[i] else frames[0])
        if self.train:
            v = self.variant if self.variant is not None else int(torch.randint(0, self.k, ()))
            m = np.stack([self._aug[v, self.pos[j]] for j in frames])
        else:
            m = np.stack([self._clean[j] for j in frames])
        flip = self.hflip_p > 0 and float(torch.rand(())) < self.hflip_p
        if flip:
            m = m[:, :, ::-1]
        steer = float(lab["steering"][i])
        return {"mask": torch.from_numpy(np.ascontiguousarray(m)).float().div_(255.0),
                "steering": torch.tensor(-steer if flip else steer, dtype=torch.float32),
                "state": torch.tensor(int(lab["state"][i])), "speed": torch.tensor(float(lab["speed"][i])),
                "v_target": torch.tensor(float(lab["v_target"][i])), "index": torch.tensor(i)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="drive.yaml")
    ap.add_argument("--splits", nargs="+", help="teacher splits (default drivenet.splits)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    splits = args.splits or cfg["drivenet"]["splits"]
    root = build_cache([Path(cfg["teacher"]["out_dir"]) / s for s in splits],
                       Path(cfg["drivenet"]["cache_dir"]) / "+".join(splits), args.force)
    c = DriveCache(root)
    print(f"{root}: {len(c)} frames, {len(c.info['circuits'])} circuits, {c.info['sequences']} sequences; "
          f"state counts {np.bincount(c.lab['state'], minlength=len(STATES)).tolist()}")


if __name__ == "__main__":
    main()
