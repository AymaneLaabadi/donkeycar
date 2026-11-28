"""Indoor-scene compositing for the segmentation augmentation: ceilings, walls, floors, props, light pools.

Why: every training track comes from `gen_track`, which builds open-air roads (sky above the horizon, grass /
mud / sand / concrete around the road). Three of the four eval scenes (warren, circuit_launch,
roboracingleague_1) are INDOOR: a roof with beams and light panels, walls, shelves, cones and boxes, light
pools on the floor. The model has never seen any of that, so "sky-like above the horizon" and "open ground
around the road" are free cues it may lean on. This module paints indoor structure into the NON-ROAD pixels of
a training frame, with a simple pinhole geometry so the result looks like a plausible room, not a sticker:

    ceiling   a plane `hc` metres above the camera: distance z = f * hc / (horizon - y). Beams and light panels
              are a grid in world metres (z, x), optionally rotated (the room is not aligned with the car), so
              they shrink and converge toward the vanishing point like real roof structure.
    walls     a vertical plane at distance D: it covers rows [horizon - f*hc/D, horizon + f*cam_h/D]. The
              ceiling is only drawn where z < D, so ceiling and wall meet on the same line. Panel seams,
              doors and shelving units with coloured boxes, sized in metres.
    props     boxes, traffic cones and striped barriers standing on the ground plane (z = f * cam_h /
              (y - horizon)), sized in metres, so far props are small and near the horizon.
    floor     the ground below the wall's bottom row (below the horizon without a wall): a flat indoor colour
              (concrete / epoxy grey, dull green or blue, carpet tones) with a mild texture (texture-bank crop,
              else fine value noise) and slight darkening toward the horizon. Props and light pools go on top.
    light     soft multiplicative light pools on the floor (road included: lighting does not change labels).

Labels. Ceiling, walls and background props only replace pixels whose mask is NOT road, so the mask stays
exactly right. A prop may also be put ON the road (`indoor_props_on_road_p`, segmentation only): the pixels it
covers become background (0), which is correct (an obstacle is not drivable). DriveNet must not use that
option: its steering label assumes a clear road (drive_data.make_augment forces it to 0).

Shortcut caveat (same as the background noise): if indoor structure only ever appears next to the road
boundary, the model could learn "structure = not road". The layer edges are feathered (no pixel-exact copy of
the mask boundary), it is applied to a fraction of the samples only, and the colour jitter that follows gives
the painted pixels the same colour cast as the rest of the frame.

Geometry constants come from drive_calib.json (160x120 camera, cam_config fov 0): f = 61.5 px, camera height
1.68 m, horizon ~ row 44. They scale with the frame size; the horizon is drawn from `indoor_horizon` so the
affine augmentation's small tilt / shift is covered.

Only torch's RNG is used (DataLoader seeds it per worker), like the rest of augment.py.
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F

F_PX = 61.46        # focal length, px at 160 px width (drive_calib.json camera.f)
CAM_H = 1.68        # camera height above the ground, m (drive_calib.json camera.cam_height)
REF_W, REF_H = 160, 120
PROP_KINDS = ("box", "cone", "barrier")


# --------------------------------------------------------------------------- torch-RNG helpers
def _rand() -> float:
    return torch.rand(()).item()


def _u(lo: float, hi: float) -> float:
    return lo + (hi - lo) * _rand()


def _randint(lo: int, hi: int) -> int:
    """Inclusive on both ends."""
    return int(torch.randint(lo, hi + 1, ()).item())


def _colour(lo: float, hi: float, tint: float = 0.12) -> torch.Tensor:
    """A random, mostly desaturated colour (3,) with brightness in [lo, hi]."""
    g = _u(lo, hi)
    return (g * (1.0 + tint * (2 * torch.rand(3) - 1))).clamp(0, 1)


def _vivid() -> torch.Tensor:
    """A saturated colour (boxes, props): one dominant channel."""
    c = torch.rand(3) * 0.35
    c[_randint(0, 2)] = _u(0.6, 1.0)
    return c


def _box_blur(x: torch.Tensor, k: int) -> torch.Tensor:
    """Box blur of an HxW map, replicate padding (k odd)."""
    if k <= 1:
        return x
    y = F.pad(x[None, None], (k // 2,) * 4, mode="replicate")
    return F.avg_pool2d(y, k, stride=1)[0, 0]


@functools.lru_cache(maxsize=8)
def _grid(h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pixel row / column coordinates, HxW each. Cached per size: callers must not modify them in place."""
    ys = torch.arange(h, dtype=torch.float32)[:, None].expand(h, w)
    xs = torch.arange(w, dtype=torch.float32)[None, :].expand(h, w)
    return ys, xs


def _band(lo: float, hi: float, h: int) -> tuple[int, int]:
    """Integer row range [a, b) covering the real rows [lo, hi) with a 1-row margin, clipped to the frame."""
    a = min(max(int(math.floor(lo)) - 1, 0), h)
    b = min(max(int(math.ceil(hi)) + 1, a), h)
    return a, b


# --------------------------------------------------------------------------- layers (3xHxW + validity)
# Layers are computed on a row band [y0, y1) only (the rows they can cover); their random draws do not depend
# on the band, so the result is the same as computing the full frame and keeping those rows.
def ceiling_layer(h: int, w: int, horizon: float, vx: float, f: float, hc: float, phi: float,
                  y1: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Ceiling plane hc m above the camera, rows [0, y1) -> (texture 3xBxW, forward distance z BxW in m; inf
    below the horizon)."""
    y1 = h if y1 is None else y1
    ys, xs = _grid(h, w)
    ys, xs = ys[:y1], xs[:y1]
    dy = horizon - ys
    above = dy > 0.5
    z = torch.where(above, f * hc / dy.clamp_min(0.5), torch.full_like(dy, float("inf")))
    zc = z.clamp(max=1e4)
    x = (xs - vx) * zc / f
    zr = zc * math.cos(phi) + x * math.sin(phi)          # room axes, rotated by phi vs the camera
    xr = -zc * math.sin(phi) + x * math.cos(phi)

    base = _colour(0.12, 0.85)
    img = base[:, None, None].expand(3, *ys.shape).clone()
    sp_z, sp_x = _u(2.0, 6.0), _u(2.0, 7.0)               # beam spacing, m
    bw = _u(0.12, 0.45)                                   # beam width, m
    tz, tx = torch.remainder(zr, sp_z), torch.remainder(xr, sp_x)
    beams = (tz < bw) | (tx < bw * _u(0.5, 1.5))
    beam_col = (base * _u(0.25, 0.7)) if _rand() < 0.6 else _colour(0.3, 0.6)
    img = torch.where(beams[None], beam_col[:, None, None], img)

    if _rand() < 0.85:                                    # light panels between the beams
        lz, lx = _u(0.4, 1.4), _u(0.3, 1.6)
        lights = ((tz - sp_z / 2).abs() < lz / 2) & ((tx - sp_x / 2).abs() < lx / 2)
        if _rand() < 0.4:                                 # only every other panel is on
            lights &= torch.remainder(torch.floor(zr / sp_z) + torch.floor(xr / sp_x), 2) == 0
        light_col = (torch.tensor([1.0, 0.97, 0.9]) * _u(0.9, 1.0)) if _rand() < 0.5 else \
            (torch.tensor([0.92, 0.97, 1.0]) * _u(0.9, 1.0))
        img = torch.where(lights[None], light_col[:, None, None], img)

    # far away: the pattern is finer than a pixel (aliasing) and the room gets darker -> blend to a far colour
    far = (base * _u(0.4, 0.9))[:, None, None]
    fade = (dy / (3.0 * h / REF_H)).clamp(0, 1)[None]     # last ~3 px above the horizon: no pattern
    att = (1.0 / (1.0 + zc / _u(15.0, 60.0)))[None]
    img = (img * att + far * (1 - att)) * fade + far * (1 - fade)
    return img.clamp(0, 1), z


def wall_layer(h: int, w: int, horizon: float, vx: float, f: float, dist: float,
               y0: int = 0, y1: int | None = None) -> torch.Tensor:
    """Vertical wall facing the camera at `dist` m, rows [y0, y1): 3xBxW texture (panels, doors, shelving)."""
    ys, xs = _grid(h, w)
    ys, xs = ys[y0:y1], xs[y0:y1]
    X = (xs - vx) * dist / f                              # m, lateral
    Y = CAM_H + (horizon - ys) * dist / f                 # m above the ground
    base = _colour(0.25, 0.85)
    img = base[:, None, None].expand(3, *ys.shape).clone()

    sp = _u(1.0, 4.0)                                     # panel seams
    seams = torch.remainder(X, sp) < max(0.04, 0.6 * dist / f)
    img = torch.where(seams[None], (base * 0.6)[:, None, None], img)

    if _rand() < 0.5:                                     # a skirting band at the floor
        band = (Y > 0) & (Y < _u(0.1, 0.4))
        img = torch.where(band[None], (base * 0.4)[:, None, None], img)

    for _ in range(_randint(0, 3)):                       # doors / roller shutters
        a, dw = _u(-15.0, 15.0), _u(0.9, 4.0)
        door = (X > a) & (X < a + dw) & (Y > 0) & (Y < _u(2.0, 4.0))
        img = torch.where(door[None], _colour(0.1, 0.7)[:, None, None], img)

    if _rand() < 0.6:                                     # shelving units with coloured boxes
        for _ in range(_randint(1, 3)):
            a, sw = _u(-15.0, 12.0), _u(2.0, 8.0)
            cw, chh = _u(0.4, 0.9), _u(0.35, 0.7)
            unit = (X > a) & (X < a + sw) & (Y > 0) & (Y < _u(1.5, 3.5))
            ix = torch.floor((X - a) / cw).long().clamp(0, 31)
            iy = torch.floor(Y / chh).long().clamp(0, 15)
            table = torch.rand(32, 16, 3) * 0.35          # one saturated colour per slot (vectorised _vivid)
            table.scatter_(2, torch.randint(0, 3, (32, 16, 1)), 0.6 + 0.4 * torch.rand(32, 16, 1))
            table *= 0.5 + 0.5 * torch.rand(32, 16, 1)
            boxes = table[ix, iy].permute(2, 0, 1)        # 3xHxW
            shelf = torch.remainder(Y, chh) < 0.05        # the shelf boards
            gap = _rand_mask(ix, iy, 0.25)                # some empty slots
            col = torch.where(shelf[None] | gap[None], torch.full_like(boxes, 0.15), boxes)
            img = torch.where(unit[None], col, img)
    return img.clamp(0, 1)


def _rand_mask(ix: torch.Tensor, iy: torch.Tensor, p: float) -> torch.Tensor:
    t = torch.rand(32, 16) < p
    return t[ix, iy]


# Indoor floor colour families (RGB at mid brightness): concrete / epoxy grey, dull green, dull blue, carpet tones.
FLOOR_FAMILIES = (
    ((0.55, 0.55, 0.53), (0.40, 0.42, 0.44), (0.62, 0.60, 0.56)),   # concrete / epoxy grey
    ((0.34, 0.45, 0.36), (0.42, 0.50, 0.40)),                       # dull (epoxy / sports-floor) green
    ((0.33, 0.40, 0.50), (0.42, 0.47, 0.55)),                       # dull blue
    ((0.45, 0.36, 0.30), (0.38, 0.30, 0.32), (0.36, 0.36, 0.42), (0.50, 0.44, 0.36)),   # carpet tones
)


def floor_layer(h: int, w: int, horizon: float, bank=None, y0: int = 0) -> torch.Tensor:
    """Indoor floor, rows [y0, h) -> 3xBxW: flat colour from FLOOR_FAMILIES, a mild texture (a texture-bank crop
    if `bank` is given, else fine value noise) and slight perspective darkening toward the horizon.
    The texture is drawn full-frame (its random draws depend on the size) and then cut to the band."""
    family = FLOOR_FAMILIES[_randint(0, len(FLOOR_FAMILIES) - 1)]
    base = torch.tensor(family[_randint(0, len(family) - 1)]) * _u(0.7, 1.3)
    base = (base * (1.0 + 0.06 * (2 * torch.rand(3) - 1))).clamp(0, 1)          # small per-sample tint
    if bank:
        tex = bank.sample(h, w, gray=True)                                      # luminance of a bank crop
        detail = (tex - tex.mean()) * _u(0.15, 0.4)
    else:                                                                       # fine value noise
        coarse = torch.rand(1, 1, h // 4 + 1, w // 4 + 1)
        coarse = F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        detail = ((coarse - 0.5) * 0.6 + (torch.rand(h, w) - 0.5) * 0.4) * _u(0.08, 0.2)
    detail = detail[y0:]
    ys = _grid(h, w)[0][y0:]
    t = ((ys - horizon) / max(h - horizon, 1.0)).clamp(0, 1)                    # 0 at the horizon, 1 at the bottom
    shade = 1.0 - _u(0.1, 0.3) * (1.0 - t) ** 2                                 # darker toward the horizon
    return ((base[:, None, None] * (1.0 + detail[None])) * shade[None]).clamp(0, 1)


def light_pools(img: torch.Tensor, horizon: float) -> torch.Tensor:
    """Soft bright ellipses on the floor (all pixels: lighting does not change labels)."""
    _, h, w = img.shape
    ys = torch.arange(h, dtype=torch.float32)
    xs = torch.arange(w, dtype=torch.float32)
    gain = torch.ones(h, w)
    for _ in range(_randint(1, 4)):
        cy = _u(horizon + 4, h + 10)
        cx = _u(-0.1 * w, 1.1 * w)
        sy = 0.25 * (cy - horizon) + 2                    # nearer = bigger (ground plane perspective)
        sx = sy * _u(1.5, 3.0)
        k = _u(0.15, 0.45)
        # separable Gaussian: exp(-(a^2 + b^2) / 2) = exp(-a^2 / 2) * exp(-b^2 / 2), H + W exps instead of H * W
        gain += torch.outer(k * torch.exp(-0.5 * ((ys - cy) / sy) ** 2), torch.exp(-0.5 * ((xs - cx) / sx) ** 2))
    gain *= _u(0.75, 1.0)                                 # the room is darker than daylight ...
    return (img * gain[None]).clamp(0, 1)                 # ... except under the lights


# --------------------------------------------------------------------------- props on the ground plane
def _prop_shape(kind: str, ys, xs, xb: float, yb: float, hp: float, wp: float):
    """-> (shape bool HxW, colour image 3xHxW) of a prop whose base centre is at (xb, yb) px."""
    y0 = yb - hp
    inside_y = (ys >= y0) & (ys <= yb)
    if kind == "cone":
        half = (ys - y0).clamp_min(0) / max(hp, 1e-6) * wp / 2
        shape = inside_y & ((xs - xb).abs() <= half + 0.5)
        col = torch.tensor([1.0, 0.45, 0.05]) * _u(0.8, 1.0)
        img = col[:, None, None].expand(3, *ys.shape).clone()
        t = (ys - y0) / max(hp, 1e-6)
        stripe = (t > 0.45) & (t < 0.62)
        img = torch.where(stripe[None], torch.tensor([0.95, 0.95, 0.95])[:, None, None], img)
        return shape, img
    shape = inside_y & ((xs - xb).abs() <= wp / 2)
    if kind == "barrier":
        c1 = torch.tensor([0.9, 0.1, 0.1]) if _rand() < 0.5 else torch.tensor([0.95, 0.8, 0.05])
        period = max(2.0, wp / 4)
        diag = torch.remainder(torch.floor((xs + ys) / period), 2) == 0
        img = torch.where(diag[None], c1[:, None, None], torch.tensor([0.95, 0.95, 0.95])[:, None, None])
        return shape, img
    col = _colour(0.35, 0.75) * torch.tensor([1.0, 0.82, 0.6]) if _rand() < 0.6 else _vivid()   # cardboard / bin
    img = col[:, None, None].expand(3, *ys.shape).clone()
    top = ys < y0 + 0.18 * hp
    img = torch.where(top[None], (col * 1.25).clamp(0, 1)[:, None, None], img)
    side = (xs - xb) > wp * _u(0.1, 0.35)
    img = torch.where(side[None] & ~top[None], (col * 0.7)[:, None, None], img)
    return shape, img


def add_props(img: torch.Tensor, mask: torch.Tensor, horizon: float, f: float, n: int, on_road_p: float,
              ignore_index: int = 255) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Stand n props on the ground. Background props never touch road pixels; on-road props set mask 0."""
    _, h, w = img.shape
    ys, xs = _grid(h, w)
    road = mask == 1
    placed = 0
    y_lo = int(math.ceil(horizon)) + 3
    if y_lo >= h:
        return img, mask, 0
    img, mask = img.clone(), mask.clone()              # props are written into these in place (bounding boxes)
    for _ in range(n):
        on_road = _rand() < on_road_p and bool(road.any())
        for _attempt in range(12):
            yb, xb = _randint(y_lo, h - 1), _randint(0, w - 1)
            if bool(road[yb, xb]) != on_road:
                continue
            dist = f * CAM_H / (yb - horizon)
            kind = PROP_KINDS[_randint(0, len(PROP_KINDS) - 1)]
            height = {"box": _u(0.3, 1.3), "cone": _u(0.3, 0.8), "barrier": _u(0.6, 1.1)}[kind]
            width = {"box": _u(0.4, 1.5), "cone": height * _u(0.5, 0.7), "barrier": _u(1.0, 2.5)}[kind]
            hp, wp = f * height / dist, f * width / dist
            if hp < 2.0 or hp > 0.8 * h:
                continue
            # Work in the prop's bounding box (shape + contact shadow) only: nothing outside it changes.
            shadow_h = max(1.0, 0.08 * hp)
            half_w = max(wp / 2 + 0.5, wp * 0.6)
            a, b = _band(yb - hp, yb + shadow_h, h)
            c0, c1 = _band(xb - half_w, xb + half_w, w)
            bys, bxs = ys[a:b, c0:c1], xs[a:b, c0:c1]
            broad = road[a:b, c0:c1]
            shape, pimg = _prop_shape(kind, bys, bxs, float(xb), float(yb), hp, wp)
            if not on_road and bool((shape & broad).any()):
                continue                                  # a background prop must not cover the road
            if not bool(shape.any()):
                continue
            crop = torch.where(shape[None], pimg, img[:, a:b, c0:c1])
            contact = (bys > yb) & (bys <= yb + shadow_h) & ((bxs - xb).abs() <= wp * 0.6)
            if not on_road:
                contact &= ~broad                         # a background prop leaves road pixels untouched
            img[:, a:b, c0:c1] = torch.where(contact[None], crop * 0.55, crop)   # contact shadow
            if on_road:
                mcrop = mask[a:b, c0:c1]
                mask[a:b, c0:c1] = torch.where(shape & (mcrop != ignore_index), torch.zeros_like(mcrop), mcrop)
                road = mask == 1
            placed += 1
            break
    return img, mask, placed


# --------------------------------------------------------------------------- the whole scene
def indoor_scene(img: torch.Tensor, mask: torch.Tensor, c, allow_on_road: bool = True, bank=None):
    """img 3xHxW float [0,1], mask HxW int64 {0,1,255}; c = AugmentConfig -> (img, mask, info dict).

    `bank`: optional texture bank (augment.TextureBank, anything with .sample(h, w) -> 3xHxW) for the floor
    texture; without one the floor gets fine value noise."""
    _, h, w = img.shape
    s = w / REF_W
    f = F_PX * s
    horizon = _u(*c.indoor_horizon) * h / REF_H
    vx = w / 2 + _u(-0.25, 0.25) * w
    ys, _ = _grid(h, w)
    out = img
    info = {"ceiling": False, "wall": False, "floor": False, "props": 0, "light_pools": False}

    hc = _u(*c.indoor_ceiling_height)
    dist = _u(*c.indoor_wall_dist) if _rand() < c.indoor_walls_p else float("inf")
    layer = img.clone()
    region = torch.zeros(h, w, dtype=torch.bool)
    # No indoor sample keeps open sky: the ceiling is forced when there is no wall, or when the wall's top row
    # (horizon - f*hc/dist) is below row 0, so the rows above it would keep the original sky. The ceiling covers
    # exactly the rows above the wall top (z < dist), so ceiling + wall leave no gap.
    # (_rand() is drawn first either way, so the random stream does not depend on the wall draw.)
    sky_left = not math.isfinite(dist) or horizon - f * hc / dist > 0
    # Each layer is computed on the row band it can cover (see _band) and written into `layer` there.
    top = horizon - f * hc / dist if math.isfinite(dist) else float("inf")
    if _rand() < c.indoor_ceiling_p or sky_left:
        _, b = _band(0.0, min(horizon - 0.5, top), h)       # ceiling rows: above the horizon and the wall top
        ceil, z = ceiling_layer(h, w, horizon, vx, f, hc, _u(-0.5, 0.5), y1=b)
        r = z < dist
        layer[:, :b] = torch.where(r[None], ceil, layer[:, :b])
        region[:b] |= r
        info["ceiling"] = True
    if math.isfinite(dist):
        bottom = horizon + f * CAM_H / dist
        a, b = _band(top, bottom, h)
        ysb = ys[a:b]
        r = (ysb >= top) & (ysb < bottom)
        layer[:, a:b] = torch.where(r[None], wall_layer(h, w, horizon, vx, f, dist, y0=a, y1=b), layer[:, a:b])
        region[a:b] |= r
        info["wall"] = True
    # Floor: the ground below the wall's bottom row (or below the horizon without a wall). Drawn after the
    # ceiling / wall draws and before props / light pools, so those sit on top of it.
    info["floor_start"] = horizon + f * CAM_H / dist if math.isfinite(dist) else horizon
    if _rand() < c.indoor_floor_p:
        a, _ = _band(info["floor_start"], h, h)
        r = ys[a:] >= info["floor_start"]
        layer[:, a:] = torch.where(r[None], floor_layer(h, w, horizon, bank, y0=a), layer[:, a:])
        region[a:] |= r
        info["floor"] = True
    if bool(region.any()):
        # Feathered alpha on non-road pixels only (as background_noise): no pixel-exact copy of the mask edge.
        a = _box_blur((region & (mask != 1)).float(), c.indoor_feather)[None]
        out = torch.lerp(out, layer, a)

    n_props = _randint(*c.indoor_props)
    if n_props:
        out, mask, info["props"] = add_props(out, mask, horizon, f, n_props,
                                             c.indoor_props_on_road_p if allow_on_road else 0.0)
    if _rand() < c.indoor_light_pools_p:
        out = light_pools(out, horizon)
        info["light_pools"] = True
    return out.clamp(0, 1).contiguous(), mask, info
