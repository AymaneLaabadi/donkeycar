"""Lap scoring from ground truth (evaluation only: a driver never sees any of this).

Used by every closed-loop test (teacher, learned driver) so all results are comparable.
"""

from __future__ import annotations

import numpy as np


def centreline_distance(nodes: np.ndarray, x: float, z: float) -> float:
    """Distance (m) from a point to the closed polyline through the track nodes."""
    a = nodes
    ab = np.roll(nodes, -1, axis=0) - a
    p = np.array([x, z])
    u = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0.0, 1.0)
    return float(np.min(np.linalg.norm(a + u[:, None] * ab - p, axis=1)))


class LapScore:
    """Laps from activeNode wrap-around, accepted only if the car really went round (distance driven >= 70 %
    of the track length, or node progress >= 60 % on scenes). A reset restarts the lap (it counts against it).

    Safety (generated tracks): the exact distance of the car to the track centreline (gen_track return_nodes,
    world units like pos_*) gives the margin between the car's side and the road edge every frame:
        margin = road_width / 2 - distance - car_half_width
    margin < 0: a wheel is over the outer edge line; distance > road_width / 2: the car centre is off the road.
    Scoring only: the driver never sees this."""

    def __init__(self, road_width: float | None, car_half: float, length: float | None = None,
                 nodes: list | None = None):
        self.half = None if road_width is None else road_width / 2
        self.car_half = car_half
        self.length = length
        self.nodes = None if not nodes else np.asarray(nodes, dtype=np.float64)
        self.laps: list[dict] = []
        self.prev_node, self.prev_t, self.t_start = None, None, None
        self.resets_total = 0
        self.reset_lap()

    def reset_lap(self) -> None:
        self.cur = {"frames": 0, "off_frames": 0, "edge_frames": 0, "hits": 0, "max_cte": 0.0, "v_sum": 0.0,
                    "resets": 0, "progress": 0.0, "dist": 0.0, "min_margin": float("inf"), "max_speed": 0.0}

    def car_reset(self) -> None:
        """reset_car puts the car back on node 0: the running lap is void, timing restarts."""
        self.resets_total += 1
        resets = self.cur["resets"] + 1
        self.reset_lap()
        self.cur["resets"] = resets
        self.prev_node, self.t_start = None, None

    def update(self, msg: dict) -> dict | None:
        t, node, total = float(msg["time"]), int(msg.get("activeNode", 0)), int(msg.get("totalNodes", 0) or 1)
        v, cte = float(msg.get("speed", 0.0)), abs(float(msg.get("cte", 0.0)))
        c = self.cur
        c["frames"] += 1
        if self.prev_t is not None:
            c["dist"] += v * max(0.0, min(t - self.prev_t, 0.25))
        self.prev_t = t
        if node < 0.9 * total:
            c["progress"] = max(c["progress"], node / total)
        c["v_sum"] += v
        c["max_cte"] = max(c["max_cte"], cte)
        if msg.get("hit", "none") not in ("none", None, ""):
            c["hits"] += 1
        c["max_speed"] = max(c["max_speed"], v)
        if self.half is not None and self.nodes is not None:
            d = centreline_distance(self.nodes, float(msg["pos_x"]), float(msg["pos_z"]))
            margin = self.half - d - self.car_half
            c["min_margin"] = min(c["min_margin"], margin)
            c["off_frames"] += d > self.half                      # car centre outside the road
            c["edge_frames"] += margin < 0                        # a wheel over the outer edge line
        if self.t_start is None:
            self.t_start = t
        done = None
        wrapped = self.prev_node is not None and self.prev_node > 0.7 * total and node < 0.3 * total
        went_round = c["dist"] >= 0.7 * self.length if self.length else c["progress"] >= 0.6
        if wrapped and went_round:
            done = {"lap": len(self.laps) + 1, "time_s": round(t - self.t_start, 3),
                    "standing_start": not self.laps or self.laps[-1].get("void", False) or c["resets"] > 0,
                    "distance_m": round(c["dist"], 1), "mean_speed": round(c["v_sum"] / max(c["frames"], 1), 3),
                    "max_speed": round(c["max_speed"], 2), "max_cte": round(c["max_cte"], 3),
                    "min_margin_m": None if c["min_margin"] == float("inf") else round(c["min_margin"], 3),
                    "off_track_frames": c["off_frames"],
                    "edge_frames": c["edge_frames"], "hits": c["hits"], "resets": c["resets"], "frames": c["frames"]}
            self.laps.append(done)
            self.t_start = t
            self.reset_lap()
        self.prev_node = node
        return done
