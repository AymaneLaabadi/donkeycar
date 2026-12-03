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
                "index": torch.tensor(i)}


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
