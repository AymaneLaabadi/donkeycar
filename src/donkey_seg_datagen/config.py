"""Load and check data_generation_config.yaml.

Relative paths (output.dir, sim.exe_path) are resolved against the YAML file's folder, so moving the
whole project folder does not break them (e.g. exe_path: ../Builds/DonkeySimWin/donkey_sim.exe).

Split kinds:
  generated  gen_track circuits only (train, test). Needs seed_range, plan_seed, circuits; optional
             stratify (balanced gen_track overrides, see plan.py). Seed ranges never overlap.
  scenes     one circuit per listed scene; scenes must come from eval_scenes (evaluation only).
"""

from __future__ import annotations

from pathlib import Path

import yaml

from .tracks import OVERRIDE_KEYS, STRATIFY_VALUES

CAMERA_KEYS = ("img_w", "img_h", "img_d", "img_enc", "fov", "offset_x", "offset_y", "offset_z",
               "rot_x", "rot_y", "rot_z", "fish_eye_x", "fish_eye_y")
SPLIT_KEYS = {
    "generated": {"kind", "circuits", "frames", "frame_step", "seed_range", "plan_seed", "stratify", "overrides"},
    "scenes": {"kind", "scenes", "frames", "frame_step"},
}


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = Path(cfg["output"]["dir"])
    cfg["output"]["dir"] = str(out if out.is_absolute() else path.parent / out)
    exe = (cfg.get("sim") or {}).get("exe_path")
    if exe:
        exe = Path(exe).expanduser()
        cfg["sim"]["exe_path"] = str(exe if exe.is_absolute() else (path.parent / exe).resolve())
    cfg["_config_path"] = str(path)
    validate(cfg)
    return cfg


def _fail(msg: str) -> None:
    raise SystemExit(f"config: {msg}")


def validate(cfg: dict) -> None:
    cam = cfg["camera"]
    missing = [k for k in CAMERA_KEYS if k not in cam]
    if missing:
        _fail(f"camera is missing {missing}")
    if float(cam["fish_eye_x"]) != 0 or float(cam["fish_eye_y"]) != 0:
        _fail("fish_eye_x/y must be 0 (the segmentation mask is rendered without fisheye)")
    if str(cam["img_enc"]).upper() not in ("PNG", "JPG"):
        _fail("camera.img_enc must be PNG or JPG")

    if "existing_scenes" in cfg:
        _fail("existing_scenes was replaced by eval_scenes (existing scenes are evaluation data only, "
              "collected by a 'kind: scenes' split; training uses generated tracks only)")
    if not cfg.get("generated_scene"):
        _fail("generated_scene is missing (gen_track only works in generated_road)")
    evs = cfg.get("eval_scenes")
    if not isinstance(evs, list) or not evs or not all(isinstance(s, str) and s for s in evs):
        _fail("eval_scenes must be a non-empty list of scene names")
    if len(set(evs)) != len(evs):
        _fail("eval_scenes lists a scene twice")
    if cfg["generated_scene"] in evs:
        _fail(f"eval_scenes must not contain the generated scene {cfg['generated_scene']!r}")

    splits = cfg.get("splits") or {}
    if not splits:
        _fail("no splits")
    for name, s in splits.items():
        w = f"splits.{name}"
        if "p_generated" in s:
            _fail(f"{w}.p_generated is no longer supported: training never mixes in existing scenes. "
                  "Use 'kind: generated' for train/test and a separate 'kind: scenes' split for evaluation")
        kind = s.get("kind")
        if kind not in SPLIT_KEYS:
            _fail(f"{w}.kind must be 'generated' or 'scenes' (got {kind!r})")
        unknown = set(s) - SPLIT_KEYS[kind]
        if unknown:
            _fail(f"{w} ({kind}) has unknown keys {sorted(unknown)}; allowed: {sorted(SPLIT_KEYS[kind])}")
        for k in ("frames", "frame_step"):
            if not isinstance(s.get(k), int) or s[k] < 1:
                _fail(f"{w}.{k} must be an integer >= 1")
        if kind == "generated":
            for k in ("seed_range", "plan_seed", "circuits"):
                if k not in s:
                    _fail(f"{w} (kind: generated) needs {k}")
            rng = s["seed_range"]
            if not (isinstance(rng, list) and len(rng) == 2 and all(isinstance(v, int) for v in rng)
                    and 0 <= rng[0] < rng[1]):
                _fail(f"{w}.seed_range must be [lo, hi) with 0 <= lo < hi")
            if not isinstance(s["circuits"], int) or not 1 <= s["circuits"] <= rng[1] - rng[0]:
                _fail(f"{w}.circuits must be an integer in [1, size of seed_range]")
            if not isinstance(s["plan_seed"], int):
                _fail(f"{w}.plan_seed must be an integer")
            strat = s.get("stratify", [])
            if not isinstance(strat, list) or len(set(strat)) != len(strat):
                _fail(f"{w}.stratify must be a list without duplicates")
            bad = [k for k in strat if k not in STRATIFY_VALUES]
            if bad:
                _fail(f"{w}.stratify has invalid keys {bad}; allowed gen_track overrides: {list(STRATIFY_VALUES)}")
            ov = s.get("overrides", {})
            if not isinstance(ov, dict):
                _fail(f"{w}.overrides must be a mapping of gen_track overrides")
            bad = [k for k in ov if k not in OVERRIDE_KEYS or k == "return_nodes"]
            if bad:
                _fail(f"{w}.overrides has invalid keys {bad}; allowed: {[k for k in OVERRIDE_KEYS if k != 'return_nodes']}")
            both = set(ov) & set(strat)
            if both:
                _fail(f"{w}: {sorted(both)} both in stratify and overrides")
            for k, v in ov.items():
                if isinstance(v, list) and not v:
                    _fail(f"{w}.overrides.{k} is an empty list")
        else:
            sc = s.get("scenes")
            if not isinstance(sc, list) or not sc:
                _fail(f"{w}.scenes must be a non-empty list")
            if len(set(sc)) != len(sc):
                _fail(f"{w}.scenes lists a scene twice")
            bad = [x for x in sc if x not in evs]
            if bad:
                _fail(f"{w}.scenes {bad} are not in eval_scenes {evs}")

    gen = [n for n, s in splits.items() if s["kind"] == "generated"]
    for i, a in enumerate(gen):
        for b in gen[i + 1:]:
            (alo, ahi), (blo, bhi) = splits[a]["seed_range"], splits[b]["seed_range"]
            if alo < bhi and blo < ahi:
                _fail(f"seed_range of {a} {splits[a]['seed_range']} and {b} {splits[b]['seed_range']} overlap "
                      "(seeds must never be reused)")
