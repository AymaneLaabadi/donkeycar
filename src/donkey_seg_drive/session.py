"""Sim session helpers shared by the drive tools: load a circuit, circuit / look-override CLI arguments."""

from __future__ import annotations

import argparse

from donkey_seg_datagen.simlink import SimLink
from donkey_seg_datagen.tracks import CENTRE_MODES, COLOURS, OUTDOOR_GROUNDS, SURFACE_VARIANTS, SURFACES


def load_circuit(link: SimLink, sim_cfg: dict, scene, seed, overrides) -> tuple[str, dict | None]:
    if seed is not None:
        link.ensure_scene(sim_cfg["generated_scene"])
        link.configure(sim_cfg["car"], sim_cfg["camera"])
        info = link.gen_track(seed, {**overrides, "return_nodes": "1"})   # centreline: lap scoring only
        return f"gen_s{seed}", info
    link.ensure_scene(scene)
    link.configure(sim_cfg["car"], sim_cfg["camera"])
    return scene, None


def add_circuit_args(ap: argparse.ArgumentParser, required: bool = True, scenes: bool = True) -> None:
    where = ap.add_mutually_exclusive_group(required=required)
    where.add_argument("--seed", type=int, help="generated track (gen_track)")
    if scenes:
        where.add_argument("--scene", help="existing scene, e.g. warren")
    look = ap.add_argument_group("gen_track look overrides (with --seed)")
    look.add_argument("--surface", choices=SURFACES)
    look.add_argument("--surface-variant", choices=[v for vs in SURFACE_VARIANTS.values() for v in vs])
    look.add_argument("--edge-color", choices=COLOURS)
    look.add_argument("--centre-mode", choices=CENTRE_MODES)
    look.add_argument("--centre-color", choices=COLOURS)
    look.add_argument("--ground", choices=OUTDOOR_GROUNDS + ("carpet",))
    look.add_argument("--road-width", type=float)
    look.add_argument("--layout", choices=["default", "folded"], help="close road segments: folded")
    look.add_argument("--min-gap", type=float, help="m between non-neighbouring road edges (0.3-3)")
    look.add_argument("--max-gap", type=float, help="folded: upper end of the drawn gaps, m")
    look.add_argument("--min-radius", type=float, help="minimum centreline radius of every arc, m (car: >= 6.5)")


def overrides_of(args) -> dict:
    keys = ("surface", "surface_variant", "edge_color", "centre_mode", "centre_color", "ground", "road_width",
            "layout", "min_gap", "max_gap", "min_radius")
    return {k: getattr(args, k) for k in keys if getattr(args, k, None) is not None}
