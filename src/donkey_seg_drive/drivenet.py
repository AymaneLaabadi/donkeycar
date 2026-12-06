"""DriveNet: road mask (+ speed) -> steering angle (regression) + road state (single-label classification).

Option 1 of the plan: the segmentation model is FROZEN and DriveNet sees only its output, so the mask is a strict
bottleneck (appearance cannot leak into the driving decisions).

    RGB --SegNet (frozen)--> road probability 1xHxW --crop sky--> DriveNet CNN --+-- speed --> FC --> steering (tanh)
                                                                                                 \\-> state logits (6)

Size (drivenet.model): the parameters sit almost all in the first FC layer (flattened 64 x 5 x 10 map -> fc). The
default (reduce 0, fc 256, head 128) is ~0.96 M parameters, 86 % of them in that layer. `reduce` = a 1x1 conv to
this many channels before flattening (keeps WHERE the road is, unlike global pooling, which steering needs); with
reduce 16 / fc 64 / head 64 the net is ~160 k, and with width_mult 0.5 as well ~80 k.

Input: k stacked masks (k = stack, oldest first) cropped below `crop_top` (the rows above the horizon never show
road). Speed (m/s, telemetry = wheel odometry) is concatenated before the heads: the teacher's steering depends on
it (understeer), the state does not need it but may use it.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


def conv_bn(cin: int, cout: int, k: int, s: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DriveNet(nn.Module):
    def __init__(self, stack: int = 1, n_states: int = 6, height: int = 120, width: int = 160, crop_top: int = 40,
                 width_mult: float = 1.0, dropout: float = 0.3, speed_scale: float = 40.0, reduce: int = 0,
                 fc: int = 256, head: int = 128, vt_head: bool = False):
        super().__init__()
        self.crop_top, self.speed_scale = crop_top, speed_scale
        c = [int(round(x * width_mult)) for x in (24, 36, 48, 64, 64)]
        self.features = nn.Sequential(
            conv_bn(stack, c[0], 5, 2), conv_bn(c[0], c[1], 5, 2), conv_bn(c[1], c[2], 3, 2),
            conv_bn(c[2], c[3], 3, 2), conv_bn(c[3], c[4], 3, 1), *([conv_bn(c[4], reduce, 1, 1)] if reduce else []))
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, stack, height - crop_top, width)).numel()
        self.trunk = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(n_flat, fc), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Linear(fc + 1, head), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.steer = nn.Linear(head, 1)
        self.state = nn.Linear(head, n_states)
        # target speed head (vt_head): the teacher's v_target from the IMAGE ONLY (no speed input: the teacher's
        # target is close to its current speed, the head would copy it). The raceline target already falls in the
        # braking zone before a corner and is lower for a hairpin: the anticipation the 6 states lack.
        self.vt = nn.Sequential(nn.Linear(fc, 32), nn.ReLU(inplace=True), nn.Linear(32, 1)) if vt_head else None

    def forward(self, mask: torch.Tensor, speed: torch.Tensor):
        """mask B x k x H x W road probability, speed B (m/s) -> (steering B in [-1,1], state logits B x n)
        (+ target speed B in m/s with vt_head)."""
        x = self.features(mask[:, :, self.crop_top:])
        t = self.trunk(x)
        h = self.head(torch.cat([t, (speed / self.speed_scale)[:, None]], 1))
        if self.vt is None:
            return torch.tanh(self.steer(h))[:, 0], self.state(h)
        return torch.tanh(self.steer(h))[:, 0], self.state(h), self.speed_scale * self.vt(t)[:, 0]


def locate_run(path: str | Path, folder: str) -> Path:
    """A run saved under another machine's path (e.g. trained on Kaggle: /kaggle/working/runs/<run>): if that path
    does not exist here, the run of the same name in ./<folder>/ (runs, runs_drive, ...) is used."""
    p = Path(path)
    if p.exists():
        return p
    for alt in (Path.cwd() / folder / p.name, Path(folder) / p.name):
        if alt.exists():
            return alt
    raise FileNotFoundError(f"run {p} not found (nor {Path.cwd() / folder / p.name}): copy it there")


class FrozenSeg(nn.Module):
    """The trained segmentation run, frozen: RGB B x 3k x H x W in [0,1] -> road probability B x k x H x W."""

    def __init__(self, run_dir: str | Path, checkpoint: str = "best.pt", device="cpu"):
        super().__init__()
        from donkey_seg_train.evaluate import load_model
        run_dir = locate_run(run_dir, "runs")
        self.model, ckpt = load_model(run_dir, checkpoint, device)
        self.info = {"run": str(run_dir), "checkpoint": checkpoint, "epoch": ckpt.get("epoch"),
                     "val_iou": ckpt.get("val_iou")}
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

    def train(self, mode: bool = True):            # always eval (BatchNorm statistics stay frozen)
        return super().train(False)

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        b, c, h, w = rgb.shape
        k = c // 3
        with torch.autocast(device_type=rgb.device.type, dtype=torch.float16, enabled=rgb.is_cuda):
            logit = self.model(rgb.reshape(b * k, 3, h, w))
        return torch.sigmoid(logit.float()).reshape(b, k, h, w)


def build_drivenet(cfg: dict, n_states: int, size: tuple[int, int]) -> DriveNet:
    m = cfg["model"]
    return DriveNet(stack=cfg["stack"], n_states=n_states, height=size[0], width=size[1], crop_top=m["crop_top"],
                    width_mult=m["width_mult"], dropout=m["dropout"], speed_scale=m["speed_scale"],
                    reduce=m.get("reduce", 0), fc=m.get("fc", 256), head=m.get("head", 128),
                    vt_head=m.get("vt_head", False))   # older runs: the defaults
