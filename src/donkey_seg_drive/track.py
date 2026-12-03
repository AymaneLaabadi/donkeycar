"""Centreline geometry of a generated track: from the seed (offline) or from the sim's gen_track reply.

Offline: `sdsandbox/tools/trackgen_ref.py` is the Python reference of the sim's layout generator (same RNG,
same nodes as the C# port to 1e-12 m), so a seed's track can be rebuilt without the sim. The sim places the
same nodes translated so that node 0 sits at the scene start position:
    world_i = node_i - node_0 + origin            (x, z), see TrackGenerator.cs
`gen_track` with `return_nodes: "1"` sends the world nodes; `Track.from_track_info` uses them directly.

Frame: (x, z) ground plane, metres. Normal n_i = (-t_z, t_x) of the central-difference tangent: the side
RoadBuilder calls "left" (trackgen_ref.road_edges). An offset a along n moves a point toward that edge.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass
class Track:
    nodes: np.ndarray        # (N, 2) closed centreline, ~2 m spacing, node 0 = start line (car)
    width: float             # m, road width (outer edge to outer edge, lines included)
    seed: int | None = None
    source: str = ""         # "trackgen_ref" | "sim"

    @property
    def n(self) -> int:
        return len(self.nodes)

    def tangents(self) -> np.ndarray:
        d = np.roll(self.nodes, -1, axis=0) - np.roll(self.nodes, 1, axis=0)
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def normals(self) -> np.ndarray:
        t = self.tangents()
        return np.stack([-t[:, 1], t[:, 0]], axis=1)

    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """(+normal edge, -normal edge), as RoadBuilder builds the road mesh."""
        n, h = self.normals(), self.width / 2
        return self.nodes + h * n, self.nodes - h * n

    def length(self) -> float:
        return float(np.linalg.norm(np.roll(self.nodes, -1, axis=0) - self.nodes, axis=1).sum())

    def to_world(self, origin_xz: tuple[float, float]) -> "Track":
        """Offline nodes -> the sim's world frame, given where the sim put node 0."""
        nodes = self.nodes - self.nodes[0] + np.asarray(origin_xz, dtype=np.float64)
        return Track(nodes, self.width, self.seed, self.source)

    @classmethod
    def from_seed(cls, seed: int, trackgen_ref: str | Path, road_width: float | None = None,
                  overrides: dict | None = None) -> "Track":
        """`overrides`: gen_track overrides; the layout ones (layout, min_gap, max_gap) shape the track, the look
        ones are ignored here. Needs the close-segment trackgen_ref for layout overrides."""
        ov = overrides or {}
        if road_width is None and ov.get("road_width") is not None:
            road_width = float(ov["road_width"])
        kw = {k: ov[k] for k in ("layout", "min_gap", "max_gap", "min_radius") if ov.get(k) is not None}
        r = _trackgen(str(trackgen_ref)).generate(int(seed), road_width, **kw)
        if r is None:
            raise ValueError(f"trackgen_ref: no layout for seed {seed}")
        return cls(np.asarray(r["nodes"], dtype=np.float64), float(r["width"]), int(seed), "trackgen_ref")

    @classmethod
    def from_track_info(cls, info: dict) -> "Track":
        if not info.get("nodes"):
            raise ValueError("track_info has no nodes: send gen_track with return_nodes '1'")
        return cls(np.asarray(info["nodes"], dtype=np.float64), float(info["road_width"]),
                   int(info["seed"]) if info.get("seed") is not None else None, "sim")


@lru_cache(maxsize=None)
def _trackgen(path: str):
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"trackgen_ref not found at {p} (set trackgen_ref in drive.yaml)")
    spec = importlib.util.spec_from_file_location("trackgen_ref", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
