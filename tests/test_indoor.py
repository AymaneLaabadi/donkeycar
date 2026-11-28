"""Checks for the indoor-scene augmentation (src/donkey_seg_train/data/indoor.py).

    uv run --extra torch --with pytest pytest tests -q

Synthetic frame: sky above the horizon, a road trapezoid below it, grass elsewhere. No sim and no cache needed.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from donkey_seg_train.data.augment import AugmentConfig, SegAugment
from donkey_seg_train.data.indoor import indoor_scene

H, W, HORIZON = 120, 160, 44


def synthetic_frame() -> tuple[np.ndarray, np.ndarray]:
    img = np.zeros((H, W, 3), np.uint8)
    img[:HORIZON] = (135, 190, 235)                       # sky
    img[HORIZON:] = (60, 130, 50)                         # grass
    mask = np.zeros((H, W), np.uint8)
    for y in range(HORIZON + 2, H):                       # road widening toward the camera
        half = 4 + (y - HORIZON) * 0.9
        x0, x1 = int(W / 2 - half), int(W / 2 + half)
        mask[y, max(x0, 0):min(x1, W)] = 1
        img[y, max(x0, 0):min(x1, W)] = (90, 90, 95)
    return img, mask


def tensors():
    img, mask = synthetic_frame()
    return (torch.from_numpy(img).permute(2, 0, 1).float() / 255.0, torch.from_numpy(mask).long())


def cfg(**kw) -> AugmentConfig:
    return dataclasses.replace(AugmentConfig(), indoor_p=1.0, **kw)


@pytest.mark.parametrize("seed", range(20))
def test_shapes_and_range(seed):
    torch.manual_seed(seed)
    img, mask = tensors()
    out, m, info = indoor_scene(img, mask, cfg(indoor_props_on_road_p=0.5))
    assert out.shape == (3, H, W) and out.dtype == torch.float32
    assert m.shape == (H, W) and m.dtype == torch.int64
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert set(torch.unique(m).tolist()) <= {0, 1, 255}
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("seed", range(20))
def test_mask_unchanged_without_road_props(seed):
    torch.manual_seed(seed)
    img, mask = tensors()
    _, m, _ = indoor_scene(img, mask, cfg(indoor_props_on_road_p=0.0))
    assert torch.equal(m, mask)


@pytest.mark.parametrize("seed", range(20))
def test_road_interior_untouched(seed):
    """Without light pools, road pixels farther than the feather from the background keep their colour."""
    torch.manual_seed(seed)
    img, mask = tensors()
    c = cfg(indoor_props_on_road_p=0.0, indoor_light_pools_p=0.0)
    out, _, _ = indoor_scene(img, mask, c)
    road = (mask == 1).float()
    k = c.indoor_feather + 2
    interior = -torch.nn.functional.max_pool2d(-road[None, None], k, 1, k // 2)[0, 0] > 0.5
    assert interior.any()
    assert torch.allclose(out[:, interior], img[:, interior])


def test_scene_changes_the_sky():
    changed = 0
    for seed in range(20):
        torch.manual_seed(seed)
        img, mask = tensors()
        out, _, info = indoor_scene(img, mask, cfg())
        if info["ceiling"] or info["wall"]:
            changed += int((out[:, :HORIZON - 5] - img[:, :HORIZON - 5]).abs().max() > 0.05)
    assert changed >= 15


@pytest.mark.parametrize("seed", range(50))
def test_always_some_indoor_structure(seed):
    """Every indoor sample gets a ceiling or a wall, even when both draws fail (low probabilities force it)."""
    torch.manual_seed(seed)
    img, mask = tensors()
    _, _, info = indoor_scene(img, mask, cfg(indoor_ceiling_p=0.1, indoor_walls_p=0.1))
    assert info["ceiling"] or info["wall"]


@pytest.mark.parametrize("seed", range(50))
def test_no_sky_left_above_a_wall(seed):
    """Wall always, ceiling never drawn by chance: no non-road pixel above the horizon keeps its original value
    (outside the feather band along the road), i.e. the ceiling is forced wherever the wall leaves sky above it."""
    torch.manual_seed(seed)
    img, mask = tensors()
    c = cfg(indoor_walls_p=1.0, indoor_ceiling_p=0.0, indoor_horizon=(float(HORIZON), float(HORIZON)),
            indoor_props=(0, 0), indoor_light_pools_p=0.0)
    out, _, _ = indoor_scene(img, mask, c)
    bg = (mask != 1).float()
    k = c.indoor_feather + 2
    far_from_road = -torch.nn.functional.max_pool2d(-bg[None, None], k, 1, k // 2)[0, 0] > 0.5
    check = far_from_road.clone()
    check[HORIZON - 1:] = False                          # strictly above the horizon (ceiling stops at dy > 0.5)
    kept = (out - img).abs().amax(0) < 1e-6
    assert check.any()
    assert not (kept & check).any(), f"{int((kept & check).sum())} sky pixels kept"


class FakeBank:
    """Stands in for augment.TextureBank: truthy, .sample(h, w, gray) -> 3xHxW (HxW if gray) in [0, 1]."""

    def __bool__(self):
        return True

    def sample(self, h, w, gray=False):
        tex = torch.rand(3, h, w)
        return tex.mean(0) if gray else tex


FLOOR_CASES = [(seed, walls_p, bank) for seed in range(10) for walls_p in (0.0, 1.0) for bank in (None, FakeBank())]


def floor_cfg(walls_p: float) -> AugmentConfig:
    return cfg(indoor_floor_p=1.0, indoor_walls_p=walls_p, indoor_props_on_road_p=0.0, indoor_light_pools_p=0.0)


@pytest.mark.parametrize("seed,walls_p,bank", FLOOR_CASES)
def test_floor_keeps_mask(seed, walls_p, bank):
    torch.manual_seed(seed)
    img, mask = tensors()
    _, m, info = indoor_scene(img, mask, floor_cfg(walls_p), bank=bank)
    assert info["floor"]
    assert torch.equal(m, mask)


@pytest.mark.parametrize("seed,walls_p,bank", FLOOR_CASES)
def test_floor_keeps_road_interior(seed, walls_p, bank):
    torch.manual_seed(seed)
    img, mask = tensors()
    c = floor_cfg(walls_p)
    out, _, _ = indoor_scene(img, mask, c, bank=bank)
    road = (mask == 1).float()
    k = c.indoor_feather + 2
    interior = -torch.nn.functional.max_pool2d(-road[None, None], k, 1, k // 2)[0, 0] > 0.5
    assert interior.any()
    assert torch.allclose(out[:, interior], img[:, interior])


@pytest.mark.parametrize("seed,walls_p,bank", FLOOR_CASES)
def test_floor_repaints_all_ground(seed, walls_p, bank):
    """indoor_floor_p = 1, no props / light pools: every non-road pixel below the floor start changes
    (outside the feather band along the road)."""
    torch.manual_seed(seed)
    img, mask = tensors()
    c = cfg(indoor_floor_p=1.0, indoor_walls_p=walls_p, indoor_props=(0, 0), indoor_light_pools_p=0.0)
    out, _, info = indoor_scene(img, mask, c, bank=bank)
    bg = (mask != 1).float()
    k = c.indoor_feather + 2
    check = -torch.nn.functional.max_pool2d(-bg[None, None], k, 1, k // 2)[0, 0] > 0.5
    check[:int(info["floor_start"]) + 1] = False         # strictly below the floor start
    kept = (out - img).abs().amax(0) < 1e-6
    if info["floor_start"] < H - 1:
        assert check.any()
    assert not (kept & check).any(), f"{int((kept & check).sum())} ground pixels kept"


def test_on_road_props_only_remove_road():
    found = False
    for seed in range(40):
        torch.manual_seed(seed)
        img, mask = tensors()
        _, m, info = indoor_scene(img, mask, cfg(indoor_props_on_road_p=1.0))
        assert not ((m == 1) & (mask != 1)).any()        # never creates road
        found |= bool(((m == 0) & (mask == 1)).any())
    assert found


def test_off_by_default_keeps_old_pipeline():
    """indoor_p = 0 must not consume a random draw: the old augmentation stream is unchanged."""
    img, mask = synthetic_frame()
    a, b = SegAugment(AugmentConfig()), SegAugment(dataclasses.replace(AugmentConfig(), indoor_p=0.0))
    torch.manual_seed(3)
    x1, m1, _ = a(img, mask)
    torch.manual_seed(3)
    x2, m2, p = b(img, mask)
    assert torch.equal(x1, x2) and torch.equal(m1, m2) and not p["indoor"]


def test_segaugment_flag_and_exclusive_background():
    img, mask = synthetic_frame()
    aug = SegAugment(dataclasses.replace(AugmentConfig(), indoor_p=1.0, background_p=1.0))
    torch.manual_seed(0)
    _, _, p = aug(img, mask)
    assert p["indoor"] and not p["background"]


def test_config_roundtrip_and_validation():
    c = AugmentConfig.from_dict({"indoor_p": 0.3, "indoor_props": [1, 2]})
    assert c.indoor_props == (1, 2)
    with pytest.raises(ValueError):
        AugmentConfig.from_dict({"indoor_feather": 4})
