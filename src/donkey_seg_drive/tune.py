"""Compare driver settings on several generated tracks (headless): lap time vs safety.

    python -m donkey_seg_drive.tune --seeds 700001 700002 700003 --aggression 0.6 0.8 1.0
    python -m donkey_seg_drive.tune --seeds 700001 --set planner.margin=0.4 --set control.lookahead=[2,0.4,7]

For every (setting, seed): drive --laps laps (default 2) or until --max-time, then report the best flying
lap, resets (the car got stuck or left the road for good) and frames with a wheel over the edge. The
fastest setting with 0 resets is the one to put in drive.yaml. Ground truth is used for scoring only.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import time

import yaml

from donkey_seg_datagen.config import load_config as load_sim_config
from donkey_seg_datagen.simlink import SimLink

from .config import load_config
from .drive import run


def apply_set(cfg: dict, expr: str) -> None:
    key, val = expr.split("=", 1)
    node = cfg
    *path, last = key.split(".")
    for k in path:
        node = node[k]
    if last not in node:
        raise SystemExit(f"--set: unknown key {key}")
    node[last] = yaml.safe_load(val)


def summarise(res: dict) -> dict:
    laps = res["laps"]
    flying = [l for l in laps if not l["standing_start"]] or laps
    return {"laps": len(laps), "best_s": min((l["time_s"] for l in flying), default=None),
            "resets": res.get("resets_total", 0),
            "edge_frames": sum(l["edge_frames"] for l in laps), "off_frames": sum(l["off_track_frames"] for l in laps),
            "min_margin": min((l["min_margin_m"] for l in laps if l["min_margin_m"] is not None), default=None),
            "hits": sum(l["hits"] for l in laps),
            "mean_speed": round(sum(l["mean_speed"] for l in laps) / max(len(laps), 1), 2)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="drive.yaml")
    ap.add_argument("--seeds", type=int, nargs="*", default=[700001, 700002, 700003])
    ap.add_argument("--scenes", nargs="*", default=[], help="existing scenes too, e.g. the eval scenes")
    ap.add_argument("--aggression", type=float, nargs="+", default=[None])
    ap.add_argument("--set", action="append", default=[], help="key=value override, e.g. planner.margin=0.4")
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--max-time", type=float, default=150)
    ap.add_argument("--mask", choices=["sim", "model"], default="sim")
    ap.add_argument("--run")
    ap.add_argument("--noise", type=float, default=0.0)
    a = ap.parse_args(argv)
    base = load_config(a.config)
    for s in a.set:
        apply_set(base, s)
    sim_cfg = load_sim_config(base["sim_config"])
    link = SimLink(sim_cfg, "tune_logs")
    link.start()
    rows = []
    try:
        circuits = [(s, None) for s in a.seeds] + [(None, sc) for sc in a.scenes]
        for agg, (seed, scene) in itertools.product(a.aggression, circuits):
            cfg = copy.deepcopy(base)
            args = argparse.Namespace(seed=seed, scene=scene, overrides={}, mask=a.mask, run=a.run, checkpoint="best.pt",
                                      noise=a.noise, noise_seed=seed or 0, laps=a.laps, max_time=a.max_time,
                                      aggression=agg, no_view=True)
            res = run(args, cfg, link=link, log=lambda *x: None)
            s = summarise(res)
            s.update(seed=seed, scene=scene, aggression=res["aggression"], track=res["track"], stopped=res["stopped"])
            rows.append(s)
            s["progress"] = res["progress_open"]
            print(f"aggr {s['aggression']:.2f} {f'seed {seed}' if seed else scene}: laps {s['laps']} (+{100 * s['progress']:.0f} % of the next), best {s['best_s']} s, resets {s['resets']}, "
                  f"min edge margin {s['min_margin']} m, wheel-over-edge frames {s['edge_frames']}, centre-off-road {s['off_frames']}, "
                  f"mean {s['mean_speed']} m/s ({res['stopped']})", flush=True)
    finally:
        link.shutdown()
    print("\nsummary per aggression:")
    for agg in sorted({r["aggression"] for r in rows}):
        rr = [r for r in rows if r["aggression"] == agg]
        done = [r for r in rr if r["best_s"] is not None]
        print(f"  {agg:.2f}: tracks completed {len(done)}/{len(rr)}, resets {sum(r['resets'] for r in rr)}, "
              f"mean best lap {sum(r['best_s'] for r in done) / max(len(done), 1):.2f} s, "
              f"edge frames {sum(r['edge_frames'] for r in rr)}")
    with open("tune_results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "set": a.set, "rows": rows}) + "\n")


if __name__ == "__main__":
    main()
