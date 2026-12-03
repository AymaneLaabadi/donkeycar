"""Circuit plan of a split: drawn once, saved as <output.dir>/<split>/plan.json, reused afterwards.

kind: generated  `circuits` unique gen_track seeds from seed_range, drawn with random.Random(plan_seed).
                 With `stratify: [surface]` the surfaces are assigned round-robin over a list of the 5
                 families shuffled by the same RNG, so each family gets circuits/5 (+-1) circuits; the
                 forced value is stored as overrides {"surface": ...}. Everything else (variant, colours,
                 centre line, layout, width) still comes from the seed. Several keys = independent
                 round-robins. Without stratify, overrides is {}.
kind: scenes     one circuit per listed scene (config order); evaluation only, never trained on.

seen_in_train is false for every circuit: no existing scene is ever used in train any more (the field
is kept for donkey_seg_train, which reads it).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .io_utils import atomic_write_json
from .tracks import STRATIFY_VALUES


def draw_plan(cfg: dict, split: str) -> dict:
    s = cfg["splits"][split]
    common = {"frames": int(s["frames"]), "frame_step": int(s["frame_step"]), "seen_in_train": False}
    if s["kind"] == "scenes":
        circuits = [{"index": k, "type": "existing", "id": sc, "seed": None, "scene": sc, "overrides": {}, **common}
                    for k, sc in enumerate(s["scenes"])]
        return {"split": split, "kind": "scenes", "scenes": list(s["scenes"]),
                "eval_scenes": list(cfg["eval_scenes"]), "circuits": circuits}

    rng = random.Random(int(s["plan_seed"]))
    lo, hi = (int(v) for v in s["seed_range"])
    n = int(s["circuits"])
    seeds: list[int] = []
    used: set[int] = set()
    while len(seeds) < n:
        seed = rng.randrange(lo, hi)
        if seed not in used:
            used.add(seed)
            seeds.append(seed)
    stratify = list(s.get("stratify") or [])
    cycles = {}
    for key in stratify:                       # independent round-robins, each over its own shuffled list
        values = list(STRATIFY_VALUES[key])
        rng.shuffle(values)
        cycles[key] = values
    fixed = dict(s.get("overrides") or {})       # split-wide overrides; a list = round-robin in its own order
    circuits = []
    for k, seed in enumerate(seeds):
        overrides = {key: vals[k % len(vals)] for key, vals in cycles.items()}
        for key, v in fixed.items():
            overrides[key] = v[k % len(v)] if isinstance(v, list) else v
        circuits.append({"index": k, "type": "generated", "id": f"gen_s{seed}", "seed": seed,
                         "scene": cfg["generated_scene"], "overrides": overrides, **common})
    out = {"split": split, "kind": "generated", "plan_seed": int(s["plan_seed"]), "seed_range": [lo, hi],
           "stratify": stratify, "eval_scenes": list(cfg["eval_scenes"]), "circuits": circuits}
    if fixed:                                   # only then: existing plans compare equal to a redraw
        out["overrides"] = fixed
    return out


def load_or_create_plan(cfg: dict, split: str) -> dict:
    p = Path(cfg["output"]["dir"]) / split / "plan.json"
    if p.exists():
        plan = json.loads(p.read_text(encoding="utf-8"))
        if "kind" not in plan:
            raise SystemExit(f"{p} was written by the old data layout (old simulator build, mixed train "
                             "splits). Its tracks cannot be rebuilt by the new build: set output.dir to a fresh "
                             "folder (e.g. generated_data_v2) and keep the old one as an archive.")
        if plan["circuits"] != draw_plan(cfg, split)["circuits"]:
            print(f"note: {p} differs from what data_generation_config.yaml would draw now; using the saved plan "
                  "(delete it to redraw)")
        return plan
    plan = draw_plan(cfg, split)
    atomic_write_json(p, plan)
    return plan
