"""Speed LSTM (option A): sequence of DriveNet road-state probabilities + speed -> throttle, brake.

    per frame t:  x_t = [P(state | mask_t) (6), speed_t / speed_scale, (|DriveNet steering_t|)]
    x_{t-T+1..t} --Linear+ReLU--> LSTM --Linear--> throttle (sigmoid), brake (sigmoid), v_target (aux, m/s)

speed_input "head" (lstm.speed_input): the speed is NOT part of the sequence: the LSTM sees the state history only
and the current speed joins at the output head (MLP over [LSTM output, speed]). With the speed history the model
can read the teacher's own throttle / brake back from the acceleration and copy them (it then brakes when the speed
already drops: late, and nobody brakes first when the LSTM drives); at the head it has to anticipate from the state.

Labels are the teacher's CLEAN throttle / brake (its speed controller), not the executed (perturbed) command; the
throttle bursts in the recordings are what show the model speeds that are off the teacher's plan. v_target (the
teacher's raceline target speed) is an auxiliary output: trained and shown, never used to drive.

Windows: training uses windows of `window` frames (5 s at 20 Hz) cut from the uninterrupted sequences of the
DriveNet cache (`seq`: a new one at every reset / telemetry gap). The first `burn_in` outputs of a window are not
scored (no history yet), unless the window starts at the start of a sequence, where the short history is real.
Inference does exactly what training saw: the model is re-run from a zero state over the last `window` frames at
every step (sliding window, ~100 LSTM steps of a 64-unit cell: well under a millisecond on the GPU), so there is no
hidden state that drifts over a long run.

Features: the frozen SegNet + trained DriveNet are run once over the DriveNet run's cache -> <drivenet run>/
lstm_features_clean.npz (every frame, no augmentation: what the car sees) and lstm_features_aug.npz (train
circuits, the seg training's appearance augmentation: noisier masks -> noisier probabilities, as on unseen
scenes). A training window uses the augmented features with probability `aug_p`.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from .states import STATES

INPUTS = ("state", "state_gt", "speed", "steer", "vt")   # vt = DriveNet's target speed (vt_head)   # state = DriveNet probabilities; state_gt = teacher one-hot (oracle)
VT_NORM = 10.0                                      # m/s: v_target error scale in the auxiliary loss


def n_features(inputs: list[str]) -> int:
    return sum(len(STATES) if k in ("state", "state_gt") else 1 for k in inputs)


class SpeedLSTM(nn.Module):
    def __init__(self, n_in: int, embed: int = 32, hidden: int = 64, layers: int = 1, dropout: float = 0.1,
                 speed_scale: float = 40.0, head_cols: list[int] | None = None, head_hidden: int = 32):
        """head_cols: feature columns given to the output head instead of the LSTM (speed_input "head")."""
        super().__init__()
        self.v_scale = speed_scale
        self.head_cols = list(head_cols or [])
        self.seq_cols = [c for c in range(n_in) if c not in self.head_cols]
        self.inp = nn.Sequential(nn.Linear(len(self.seq_cols), embed), nn.ReLU(inplace=True))
        self.lstm = nn.LSTM(embed, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        if self.head_cols:
            self.head = nn.Sequential(nn.Linear(hidden + len(self.head_cols), head_hidden), nn.ReLU(inplace=True))
            self.out = nn.Linear(head_hidden, 3)
        else:
            self.out = nn.Linear(hidden, 3)
        with torch.no_grad():                        # start near the label means: throttle ~0.7, brake rare, v ~ half
            self.out.bias.copy_(torch.tensor([1.0, -4.0, 0.5]))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x B x T x F -> (throttle B x T in [0,1], brake B x T in [0,1], v_target B x T m/s)."""
        xs = x[..., self.seq_cols] if self.head_cols else x
        h, _ = self.lstm(self.inp(xs))
        h = self.drop(h)
        if self.head_cols:
            h = self.head(torch.cat([h, x[..., self.head_cols]], -1))
        o = self.out(h)
        return torch.sigmoid(o[..., 0]), torch.sigmoid(o[..., 1]), self.v_scale * o[..., 2]


def speed_columns(inputs: list[str]) -> list[int]:
    """Feature columns that hold the speed."""
    cols, c = [], 0
    for k in inputs:
        w = n_features([k])
        if k == "speed":
            cols += list(range(c, c + w))
        c += w
    return cols


def head_columns(cfg: dict) -> list[int]:
    """Feature columns of the output head: the speed when speed_input is "head" (old runs: "seq")."""
    return speed_columns(cfg["inputs"]) if cfg.get("speed_input", "seq") == "head" else []


def build_lstm(cfg: dict) -> SpeedLSTM:
    return SpeedLSTM(n_features(cfg["inputs"]), cfg["embed"], cfg["hidden"], cfg["layers"], cfg["dropout"],
                     cfg["speed_scale"], head_columns(cfg), cfg.get("head_hidden", 32))


# ---------------------------------------------------------------------------- features
def feature_matrix(inputs: list[str], probs: np.ndarray, state_gt: np.ndarray, speed: np.ndarray,
                   steer: np.ndarray, speed_scale: float, vt: np.ndarray | None = None) -> np.ndarray:
    """Per-frame input vectors N x F (float32) in the order of `inputs`."""
    cols = []
    for k in inputs:
        if k == "state":
            cols.append(probs)
        elif k == "state_gt":
            cols.append(np.eye(len(STATES), dtype=np.float32)[state_gt])
        elif k == "speed":
            cols.append((speed / speed_scale)[:, None])
        elif k == "steer":
            cols.append(np.abs(steer)[:, None])     # direction-free: the speed does not depend on the turn side
        elif k == "vt":
            if vt is None:
                raise ValueError("LSTM input 'vt' needs a DriveNet trained with model.vt_head (target speed)")
            cols.append((np.asarray(vt, np.float32) / speed_scale)[:, None])
        else:
            raise ValueError(f"unknown LSTM input '{k}' (known: {', '.join(INPUTS)})")
    return np.concatenate(cols, 1).astype(np.float32)


def drivenet_features(drivenet_run: Path, device, augmented: bool, force: bool = False, log=print) -> dict:
    """Run frozen SegNet + DriveNet (best.pt) over the run's cache -> {probs N x 6, steer N, valid N} (cached in
    the run dir). augmented: train circuits only, with the appearance augmentation."""
    from torch.utils.data import DataLoader

    from .drive_data import DriveCache, DriveFrames, make_augment
    from .drivenet import FrozenSeg, build_drivenet
    from .train_drivenet import predict

    ck = torch.load(drivenet_run / "best.pt", map_location=device)
    dc = ck["cfg"]
    cache = DriveCache(ck["cache"])
    tag = "aug" if augmented else "clean"
    out_p = drivenet_run / f"lstm_features_{tag}.npz"
    key = f"{cache.info['fingerprint']}:epoch{ck['epoch']}:{tag}:v2"
    if out_p.exists() and not force:
        with np.load(out_p) as z:
            if str(z["key"]) == key:
                return {k: (z[k] if k != "vt" or bool(z["has_vt"]) else None) for k in ("probs", "steer", "valid", "vt")}
    idx = cache.indices(exclude=ck["val_circuits"]) if augmented else np.arange(len(cache))
    log(f"DriveNet features ({tag}) over {len(idx)} frames of {cache.root.name} -> {out_p.name}")
    net = build_drivenet(dc, len(STATES), tuple(cache.info["size"])).to(device)
    net.load_state_dict(ck["model"])
    from .drive_data import MaskFrames, build_mask_bank
    from .train_drivenet import uses_bank
    if uses_bank(dc):                            # the DriveNet run's mask bank: clean masks / its 1st augmented draw
        bank = build_mask_bank(cache, dc, cache.indices(exclude=ck["val_circuits"]), device, log=log)
        seg, ds = None, MaskFrames(cache, idx, bank, augmented, dc["stack"], 0.0, 0 if augmented else None)
    else:
        seg = FrozenSeg(dc["segnet_run"], dc["segnet_checkpoint"], device) if dc["input"] == "pred" else None
        aug = make_augment(dc["augment"], dc["textures"]) if augmented else None
        ds = DriveFrames(cache, idx, aug, dc["stack"])
    from .drive_data import limit_worker_threads, loader_workers
    limit_worker_threads()
    dl = DataLoader(ds, batch_size=dc["batch_size"], shuffle=False,
                    num_workers=loader_workers(dc, isinstance(ds, MaskFrames))[0], persistent_workers=False)
    pred = predict(net, seg, dl, device)
    n = len(cache)
    probs = np.zeros((n, len(STATES)), np.float32)
    steer = np.zeros(n, np.float32)
    valid = np.zeros(n, bool)
    i = pred["index"]
    probs[i] = torch.softmax(torch.from_numpy(pred["logits"]), 1).numpy()
    steer[i] = pred["steer"]
    valid[i] = True
    vt = None
    if "vt" in pred:
        vt = np.zeros(n, np.float32)
        vt[i] = pred["vt"]
    np.savez(out_p, probs=probs, steer=steer, valid=valid, vt=vt if vt is not None else np.zeros(1, np.float32),
             has_vt=np.array(vt is not None), key=np.array(key))
    return {"probs": probs, "steer": steer, "valid": valid, "vt": vt}


# ---------------------------------------------------------------------------- windows
def sequences(lab: dict, idx: np.ndarray) -> list[np.ndarray]:
    """Contiguous runs of `idx` that share a `seq` id (idx sorted; a sequence never spans two circuits)."""
    idx = np.sort(idx)
    if not len(idx):
        return []
    s = lab["seq"][idx]
    cut = np.flatnonzero((np.diff(s) != 0) | (np.diff(idx) != 1)) + 1
    return np.split(idx, cut)


class LstmWindows(Dataset):
    """Windows of up to `window` frames -> dict(x T x F, y T x 3 (throttle, brake, v_target), score T bool).
    feats: list of N x F matrices (clean first); a window takes feats[1] (augmented) with probability aug_p
    where it exists for all its frames."""

    def __init__(self, lab: dict, idx: np.ndarray, feats: list[np.ndarray], aug_valid: np.ndarray | None,
                 window: int, burn_in: int, stride: int, aug_p: float = 0.0):
        self.lab, self.feats, self.aug_valid, self.aug_p = lab, feats, aug_valid, aug_p
        self.window, self.burn_in = window, burn_in
        self.items = []                              # (frame indices, starts at the sequence start)
        for seq in sequences(lab, idx):
            starts = list(range(0, max(len(seq) - window, 0) + 1, stride))
            if len(seq) > window and starts[-1] != len(seq) - window:
                starts.append(len(seq) - window)     # cover the end of the sequence too
            for s in starts:
                w = seq[s:s + window]
                if len(w) > burn_in or s == 0:
                    self.items.append((w, s == 0))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int) -> dict:
        w, at_start = self.items[k]
        f = self.feats[0]
        if len(self.feats) > 1 and self.aug_p > 0 and np.random.rand() < self.aug_p and self.aug_valid[w].all():
            f = self.feats[1]
        score = np.ones(len(w), bool)
        if not at_start:
            score[:self.burn_in] = False
        y = np.stack([self.lab["throttle"][w], self.lab["brake"][w], self.lab["v_target"][w]], 1)
        return {"x": torch.from_numpy(f[w]), "y": torch.from_numpy(y.astype(np.float32)),
                "score": torch.from_numpy(score), "index": torch.from_numpy(w)}


class SeqWindows(Dataset):
    """Windows over free-standing sequences (closed-loop DAgger rollouts): seqs = [(x L x F, y L x 3)], same
    windowing as LstmWindows."""

    def __init__(self, seqs: list[tuple[np.ndarray, np.ndarray]], window: int, burn_in: int, stride: int):
        self.seqs, self.burn_in, self.items = seqs, burn_in, []
        for q, (x, _) in enumerate(seqs):
            n = len(x)
            starts = list(range(0, max(n - window, 0) + 1, stride))
            if n > window and starts[-1] != n - window:
                starts.append(n - window)
            for s in starts:
                if min(window, n - s) > burn_in or s == 0:
                    self.items.append((q, s, min(s + window, n)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int) -> dict:
        q, s, e = self.items[k]
        x, y = self.seqs[q]
        score = np.ones(e - s, bool)
        if s > 0:
            score[:self.burn_in] = False
        return {"x": torch.from_numpy(x[s:e]), "y": torch.from_numpy(y[s:e]), "score": torch.from_numpy(score),
                "index": torch.full((e - s,), -1, dtype=torch.long)}


def collate(batch: list[dict]) -> dict:
    """Right-pad to the longest window; padded steps have score False (an LSTM step only sees the past, so the
    padding never changes a real output)."""
    t = max(len(b["x"]) for b in batch)
    out = {}
    for k, fill in (("x", 0.0), ("y", 0.0), ("score", False), ("index", -1)):
        ref = batch[0][k]
        arr = torch.full((len(batch), t) + tuple(ref.shape[1:]), fill, dtype=ref.dtype)
        for i, b in enumerate(batch):
            arr[i, :len(b[k])] = b[k]
        out[k] = arr
    return out


@torch.no_grad()
def sliding_predict(model: SpeedLSTM, x: np.ndarray, window: int, device, batch: int = 4096) -> np.ndarray:
    """Exactly the live behaviour over one sequence x (L x F): output at frame e = last output of the model run
    from a zero state over frames [max(0, e-window+1), e] -> L x 3 (throttle, brake, v_target)."""
    model.eval()
    xt = torch.from_numpy(x).to(device)
    n = len(x)
    out = np.zeros((n, 3), np.float32)
    k = min(window - 1, n)
    if k:                                            # frames with a short history: one run from the sequence start
        th, br, vt = model(xt[None, :k])
        out[:k] = torch.stack([th[0], br[0], vt[0]], 1).float().cpu().numpy()
    if n >= window:
        wins = xt.unfold(0, window, 1).permute(0, 2, 1)          # (n - window + 1) x window x F
        for s in range(0, len(wins), batch):
            th, br, vt = model(wins[s:s + batch])
            out[window - 1 + s:window - 1 + s + len(th)] = \
                torch.stack([th[:, -1], br[:, -1], vt[:, -1]], 1).float().cpu().numpy()
    return out


# ---------------------------------------------------------------------------- live
class LstmDriver:
    """Live: DriveNet outputs + speed -> (throttle, brake, v_target) with the sliding-window inference."""

    def __init__(self, run: Path, device):
        ck = torch.load(run / "best.pt", map_location=device)
        self.cfg, self.device = ck["cfg"], device
        if "state_gt" in self.cfg["inputs"]:
            raise SystemExit(f"{run} was trained on the teacher's TRUE state (oracle ablation): not drivable")
        self.model = build_lstm(self.cfg).to(device).eval()
        self.model.load_state_dict(ck["model"])
        from .drivenet import locate_run
        self.drivenet_run = locate_run(ck["drivenet_run"], "runs_drive")
        self.window = int(self.cfg["window"])
        self.hist: deque = deque(maxlen=self.window)
        self.info = {"run": str(run), "epoch": ck["epoch"], "inputs": self.cfg["inputs"], "val": ck.get("val")}
        self.ms = 0.0

    def reset(self) -> None:
        self.hist.clear()

    @torch.inference_mode()
    def __call__(self, probs: np.ndarray, speed: float, steer: float, vt: float | None = None) -> tuple[float, float, float]:
        import time
        t0 = time.perf_counter()
        f = feature_matrix(self.cfg["inputs"], np.asarray(probs, np.float32)[None], np.zeros(1, np.int64),
                           np.array([speed], np.float32), np.array([steer], np.float32), self.cfg["speed_scale"],
                           None if vt is None else np.array([vt], np.float32))[0]
        self.hist.append(f)
        x = torch.from_numpy(np.stack(self.hist)).to(self.device)[None]
        th, br, vt = self.model(x)
        self.ms = 1000 * (time.perf_counter() - t0)
        return float(th[0, -1]), float(br[0, -1]), float(vt[0, -1])
