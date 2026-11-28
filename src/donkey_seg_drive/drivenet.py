"""DriveNet: road mask (+ speed) -> steering angle (regression) + road state (single-label classification).

Option 1 of the plan: the segmentation model is FROZEN and DriveNet sees only its output, so the mask is a strict
bottleneck (appearance cannot leak into the driving decisions).

    RGB --SegNet (frozen)--> road probability 1xHxW --crop sky--> DriveNet CNN --+-- speed --> FC --> steering (tanh)
                                                                                                 \\-> state logits (6)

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
                 width_mult: float = 1.0, dropout: float = 0.3, speed_scale: float = 40.0):
        super().__init__()
        self.crop_top, self.speed_scale = crop_top, speed_scale
        c = [int(round(x * width_mult)) for x in (24, 36, 48, 64, 64)]
        self.features = nn.Sequential(
            conv_bn(stack, c[0], 5, 2), conv_bn(c[0], c[1], 5, 2), conv_bn(c[1], c[2], 3, 2),
            conv_bn(c[2], c[3], 3, 2), conv_bn(c[3], c[4], 3, 1))
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, stack, height - crop_top, width)).numel()
        self.trunk = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(n_flat, 256), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Linear(256 + 1, 128), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.steer = nn.Linear(128, 1)
        self.state = nn.Linear(128, n_states)

    def forward(self, mask: torch.Tensor, speed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """mask B x k x H x W road probability, speed B (m/s) -> (steering B in [-1,1], state logits B x n)."""
        x = self.features(mask[:, :, self.crop_top:])
        h = self.head(torch.cat([self.trunk(x), (speed / self.speed_scale)[:, None]], 1))
        return torch.tanh(self.steer(h))[:, 0], self.state(h)


class FrozenSeg(nn.Module):
    """The trained segmentation run, frozen: RGB B x 3k x H x W in [0,1] -> road probability B x k x H x W."""

    def __init__(self, run_dir: str | Path, checkpoint: str = "best.pt", device="cpu"):
        super().__init__()
        from donkey_seg_train.evaluate import load_model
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
                    width_mult=m["width_mult"], dropout=m["dropout"], speed_scale=m["speed_scale"])
