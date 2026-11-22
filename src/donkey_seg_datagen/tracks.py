"""gen_track vocabulary of the simulator (sdsandbox docs/SEGMENTATION.md, "Generated tracks").

One place for the values the sim draws per seed, the override names it accepts and the track_info
keys, so config validation, plan drawing, the collector and verify all agree.
"""

from __future__ import annotations

SURFACE_VARIANTS: dict[str, tuple[str, ...]] = {
    "asphalt": ("asphalt_grey", "asphalt_coarse", "asphalt_dark"),
    "concrete": ("concrete_cast", "concrete_slab", "concrete_panels", "concrete_polished"),
    "dirt": ("dirt_track", "dirt_rocky"),
    "sand": ("sand",),
    "carpet": ("carpet_office", "carpet_weave", "carpet_grey", "carpet_blue", "carpet_green", "carpet_red"),
}
SURFACES: tuple[str, ...] = tuple(SURFACE_VARIANTS)
COLOURS: tuple[str, ...] = ("white", "yellow", "orange", "red", "blue", "green")
CENTRE_MODES: tuple[str, ...] = ("none", "solid", "dashed")
OUTDOOR_GROUNDS: tuple[str, ...] = ("grass", "mud", "sand", "concrete")   # carpet tracks: ground = carpet

# Overrides gen_track accepts (all sent as strings). Every value is drawn from the seed first and
# then replaced, so forcing one never changes the others.
OVERRIDE_KEYS = ("road_width", "surface", "surface_variant", "edge_color", "centre_mode", "centre_color",
                 "ground", "return_nodes")
# Keys a plan may stratify on (balanced round-robin over all values).
STRATIFY_VALUES: dict[str, tuple[str, ...]] = {"surface": SURFACES, "edge_color": COLOURS,
                                               "centre_mode": CENTRE_MODES}
# Keys only the new build's track_info has; their absence means an old simulator build.
NEW_TRACK_KEYS = ("surface", "surface_variant", "edge_color", "corners")
# What every saved meta row carries about the look of its track (per-surface metrics later).
LOOK_KEYS = ("surface", "surface_variant", "edge_color", "centre_mode", "centre_color", "ground",
             "road_width", "corners")


def look(info: dict) -> dict:
    """Compact look dict of a generated track, for meta rows."""
    return {k: info.get(k) for k in LOOK_KEYS}


def override_mismatches(info: dict, overrides: dict | None) -> list[str]:
    """Forced values that the track_info reply does not show (empty = all applied)."""
    bad = []
    for k, v in (overrides or {}).items():
        if k == "return_nodes":
            continue
        got = info.get(k)
        if k == "road_width":
            ok = got is not None and abs(float(got) - float(v)) < 1e-3
        else:
            ok = str(got) == str(v)
        if not ok:
            bad.append(f"{k}: forced {v!r}, track_info has {got!r}")
    return bad


def short_variant(surface: str | None, variant: str | None) -> str:
    """'concrete', 'concrete_polished' -> 'concrete/polished' (panel text)."""
    if not variant:
        return str(surface)
    return f"{surface}/{variant.removeprefix(f'{surface}_')}"
