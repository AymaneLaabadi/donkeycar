"""Check the teacher recordings before training: integrity, sequences, label statistics, class weights, val split.

    python -m donkey_seg_drive.data_check --split train            # report + plots -> out/teacher_check/
    python -m donkey_seg_drive.data_check --split train --deep     # also decode every image / mask (slower)

FAIL (exit code 1): missing image / mask file, frame numbers not 0..n-1, `step` not +1 inside an episode or not 0
at an episode start, label out of range, summary.json frame count != meta rows, (--deep) mask values outside
{0,1} or image size != the camera config.
WARN: dropped telemetry frames (telemetry_seq gaps) and sim-time steps far from the telemetry period, resets,
frames with a wheel over the edge.

Statistics: frames per road state (overall, per circuit, per surface), speed / target speed / |steering| per
state (does each state mean a different speed? the LSTM relies on it), perturbation share and how far the
car got off the raceline during perturbations, edge margins. Proposed: class weights for the state head
(inverse frequency, normalised to mean 1, capped) and a validation split by circuit (first circuit of each
surface family, as for the segmentation model). Written to <out>/report.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import load_config
from .states import STATE_COLOURS, STATES


def load_circuits(root: Path) -> dict[str, tuple[list[dict], dict]]:
    out = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.endswith(".partial")):
        meta = d / "meta.jsonl"
        if not meta.exists():
            continue
        rows = [json.loads(l) for l in meta.read_text(encoding="utf-8").splitlines() if l.strip()]
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8")) if (d / "summary.json").exists() else {}
        out[d.name] = (rows, summ)
    return out


def check_circuit(d: Path, rows: list[dict], summ: dict, deep: bool, cam: dict, period: float) -> tuple[list, list, dict]:
    fails, warns = [], []
    if not summ:
        fails.append("no summary.json")
    elif summ.get("frames") != len(rows):
        fails.append(f"summary frames {summ.get('frames')} != {len(rows)} meta rows")
    if [r["frame"] for r in rows] != list(range(len(rows))):
        fails.append("frame numbers are not 0..n-1")
    missing = [r["frame"] for r in rows if not (d / r["image_file"]).exists() or not (d / r["mask_file"]).exists()]
    if missing:
        fails.append(f"{len(missing)} frames without image/mask file (first {missing[:5]})")
    bad_step = 0
    for a, b in zip(rows, rows[1:]):
        if b["episode"] == a["episode"]:
            bad_step += b["step"] != a["step"] + 1
        else:
            bad_step += b["episode"] != a["episode"] + 1 or b["step"] != 0
    if rows and (rows[0]["episode"] != 0 or rows[0]["step"] != 0):
        bad_step += 1
    if bad_step:
        fails.append(f"{bad_step} broken episode/step transitions")
    lab = np.array([[r["label"]["steering"], r["label"]["throttle"], r["label"]["brake"], r["label"]["state"]] for r in rows])
    if len(lab) and (np.abs(lab[:, 0]).max() > 1 + 1e-6 or lab[:, 1:3].min() < 0 or lab[:, 1:3].max() > 1 + 1e-6
                     or lab[:, 3].min() < 0 or lab[:, 3].max() >= len(STATES)):
        fails.append("label out of range")
    # sequences: telemetry gaps / sim-time steps (only inside episodes)
    gaps, dts = [], []
    for a, b in zip(rows, rows[1:]):
        if b["episode"] == a["episode"]:
            gaps.append(b["telemetry_seq"] - a["telemetry_seq"])
            dts.append(float(b["sim_time"]) - float(a["sim_time"]))
    gaps, dts = np.array(gaps), np.array(dts)
    n_gap = int((gaps > 1).sum()) if len(gaps) else 0
    n_dt = int((np.abs(dts - period) > 0.5 * period).sum()) if len(dts) else 0
    if n_gap:
        warns.append(f"{n_gap} dropped-telemetry gaps (max {int(gaps.max()) - 1} frames)")
    if n_dt:
        warns.append(f"{n_dt} sim-time steps off the {period * 1000:.0f} ms period (range {dts.min() * 1000:.0f}.."
                     f"{dts.max() * 1000:.0f} ms)")
    if summ.get("resets"):
        warns.append(f"{summ['resets']} resets")
    if deep:
        from PIL import Image
        bad_m = bad_i = 0
        for r in rows:
            m = np.asarray(Image.open(d / r["mask_file"]))
            bad_m += not set(np.unique(m).tolist()) <= {0, 1}
            with Image.open(d / r["image_file"]) as im:
                bad_i += im.size != (int(cam["img_w"]), int(cam["img_h"]))
        if bad_m:
            fails.append(f"{bad_m} masks with values outside {{0,1}}")
        if bad_i:
            fails.append(f"{bad_i} images with a size other than {cam['img_w']}x{cam['img_h']}")
    seq = {"gaps": n_gap, "dt_off": n_dt, "dt_median_ms": round(float(np.median(dts)) * 1000, 1) if len(dts) else None,
           "episodes": len({r["episode"] for r in rows}),
           "episode_lengths": list(Counter(r["episode"] for r in rows).values())}
    return fails, warns, seq


def class_weights(counts: np.ndarray, cap: float) -> np.ndarray:
    w = counts.sum() / np.maximum(counts, 1) / len(counts)
    w = np.minimum(w / w.mean(), cap)
    return w / w.mean()


def val_split(circuits: dict) -> list[str]:
    """First circuit of each surface family in recording (= plan) order."""
    seen, out = set(), []
    order = sorted(circuits, key=lambda c: circuits[c][0][0]["wall_time"] if circuits[c][0] else 0)
    for c in order:
        surf = circuits[c][0][0]["track"]["surface"] if circuits[c][0] else None
        if surf not in seen:
            seen.add(surf)
            out.append(c)
    return out


# ---------------------------------------------------------------------------- plots
def plots(circuits: dict, root: Path, out: Path, n_preview: int, seed: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    allr = [r for rows, _ in circuits.values() for r in rows]
    st = np.array([r["label"]["state"] for r in allr])
    v = np.array([r["telemetry"]["speed"] for r in allr])
    vt = np.array([r["label"]["v_target"] for r in allr])
    steer = np.array([r["label"]["steering"] for r in allr])
    brake = np.array([r["label"]["brake"] for r in allr])
    thr = np.array([r["label"]["throttle"] for r in allr])

    fig, axs = plt.subplots(1, 4, figsize=(18, 4.2))
    for ax, data, name in ((axs[0], v, "speed (m/s)"), (axs[1], vt, "target speed (m/s)"),
                           (axs[2], np.abs(steer), "|steering| label"), (axs[3], thr - brake, "throttle - brake label")):
        parts = ax.violinplot([data[st == k] for k in range(len(STATES))], showmedians=True, widths=0.8)
        for k, b in enumerate(parts["bodies"]):
            b.set_facecolor(STATE_COLOURS[k])
            b.set_alpha(0.7)
        ax.set_xticks(range(1, len(STATES) + 1), [s.replace("_", "\n") for s in STATES], fontsize=8)
        ax.set_title(name, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("teacher labels per road state (all circuits)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "labels_per_state.png", dpi=110)
    plt.close(fig)

    # one circuit timeline (the first), first 30 s
    name = sorted(circuits)[0]
    rows = circuits[name][0][:600]
    t = np.array([float(r["sim_time"]) for r in rows])
    t -= t[0]
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(15, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 3, 0.6]})
    a1.plot(t, [r["telemetry"]["speed"] for r in rows], label="speed")
    a1.plot(t, [r["label"]["v_target"] for r in rows], label="target speed (label)")
    a1.set_ylabel("m/s")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)
    a2.plot(t, [r["label"]["steering"] for r in rows], label="steering label (teacher)")
    a2.plot(t, [r["exec"]["steering"] for r in rows], label="steering executed", alpha=0.7)
    pert = np.array([r["perturb"]["steering"] != 0 for r in rows])
    a2.fill_between(t, -1, 1, where=pert, color="orange", alpha=0.2, label="perturbation")
    a2.set_ylim(-1.05, 1.05)
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3)
    a3.imshow(np.array([[r["label"]["state"] for r in rows]]), aspect="auto", cmap=ListedColormap(STATE_COLOURS),
              vmin=-0.5, vmax=len(STATES) - 0.5, extent=(t[0], t[-1], 0, 1), interpolation="nearest")
    a3.set_yticks([])
    a3.set_xlabel("time (s)")
    fig.suptitle(f"{name}: first {t[-1]:.0f} s", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f"timeline_{name}.png", dpi=110)
    plt.close(fig)

    # preview grid: random frames per state
    rng = random.Random(seed)
    per = defaultdict(list)
    for c, (rows, _) in circuits.items():
        for r in rows:
            per[r["label"]["state"]].append((c, r))
    fig, axs = plt.subplots(len(STATES), n_preview, figsize=(2.2 * n_preview, 2.0 * len(STATES)))
    for k in range(len(STATES)):
        pick = rng.sample(per[k], min(n_preview, len(per[k])))
        for j in range(n_preview):
            ax = axs[k, j]
            ax.axis("off")
            if j >= len(pick):
                continue
            c, r = pick[j]
            img = np.asarray(Image.open(root / c / r["image_file"]).convert("RGB")).astype(np.float32)
            m = np.asarray(Image.open(root / c / r["mask_file"])) == 1
            img[m] = 0.7 * img[m] + 0.3 * np.array([0, 255, 0])
            ax.imshow(img.astype(np.uint8))
            ax.set_title(f"s{r['label']['steering']:+.2f} v{r['telemetry']['speed']:.0f}/{r['label']['v_target']:.0f}"
                         + (" P" if r["perturb"]["steering"] else ""), fontsize=7)
        axs[k, 0].text(-8, 60, STATES[k], rotation=90, va="center", ha="right", fontsize=9, color=STATE_COLOURS[k],
                       fontweight="bold")
    fig.suptitle("random frames per road state (label: steering, speed / target; P = perturbed)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "preview_per_state.png", dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="drive.yaml")
    ap.add_argument("--split", default="train")
    ap.add_argument("--deep", action="store_true", help="decode every image and mask")
    ap.add_argument("--preview", type=int, default=8, help="frames per state in the preview grid")
    ap.add_argument("--weight-cap", type=float, default=5.0, help="max class weight before renormalising")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    root = Path(cfg["teacher"]["out_dir"]) / args.split
    if not root.exists():
        raise SystemExit(f"{root} not found")
    from donkey_seg_datagen.config import load_config as load_sim_config
    cam = load_sim_config(cfg["sim_config"])["camera"]
    calib = json.loads(Path(cfg["calib_file"]).read_text(encoding="utf-8"))
    period = 1.0 / float(calib.get("telemetry_hz", 20.0))
    out = Path(cfg["states"]["out_dir"]).parent / "teacher_check"
    circuits = load_circuits(root)
    partial = [p.name for p in root.iterdir() if p.name.endswith(".partial")]
    print(f"{root}: {len(circuits)} circuits{f', {len(partial)} unfinished (.partial, ignored)' if partial else ''}")

    n_fail = 0
    per_circuit = {}
    for c, (rows, summ) in circuits.items():
        f, w, seq = check_circuit(root / c, rows, summ, args.deep, cam, period)
        n_fail += len(f)
        cnt = np.bincount([r["label"]["state"] for r in rows], minlength=len(STATES))
        marg = np.array([r["teacher"]["edge_margin"] for r in rows])
        fl = [l["time_s"] for l in summ.get("laps", []) if not l["standing_start"]]
        per_circuit[c] = {"frames": len(rows), "surface": rows[0]["track"]["surface"] if rows else None,
                          "width": rows[0]["track"]["road_width"] if rows else None, "state_counts": cnt.tolist(),
                          "best_lap": min(fl) if fl else None, "estimate": summ.get("raceline_lap_estimate"),
                          "edge_frames": int((marg < 0).sum()), **seq, "fails": f, "warns": w}
        tag = "FAIL" if f else ("warn" if w else "ok  ")
        print(f"  {tag} {c:>12} {len(rows):5d} fr, {seq['episodes']} ep, dt {seq['dt_median_ms']} ms"
              + (f" | FAIL: {'; '.join(f)}" if f else "") + (f" | {'; '.join(w)}" if w else ""))

    allr = [r for rows, _ in circuits.values() for r in rows]
    st = np.array([r["label"]["state"] for r in allr])
    counts = np.bincount(st, minlength=len(STATES))
    v = np.array([r["telemetry"]["speed"] for r in allr])
    vt = np.array([r["label"]["v_target"] for r in allr])
    steer = np.abs([r["label"]["steering"] for r in allr])
    brk = np.array([r["label"]["brake"] for r in allr])
    pert = np.array([r["perturb"]["steering"] != 0 for r in allr])
    lat = np.abs([r["teacher"]["lat_err"] for r in allr])
    marg = np.array([r["teacher"]["edge_margin"] for r in allr])
    w = class_weights(counts, args.weight_cap)
    print(f"\n{len(allr)} frames, {len(circuits)} circuits, {sum(p['episodes'] for p in per_circuit.values())} episodes")
    print(f"{'state':>14} {'frames':>7} {'%':>6} {'speed med':>9} {'p10..p90':>11} {'target med':>10} {'|steer| med':>11} "
          f"{'braking %':>9} {'weight':>7}")
    for k, name in enumerate(STATES):
        m = st == k
        if not m.any():
            print(f"{name:>14} {0:7d}")
            continue
        print(f"{name:>14} {counts[k]:7d} {100 * counts[k] / len(st):6.1f} {np.median(v[m]):9.1f} "
              f"{np.percentile(v[m], 10):5.1f}..{np.percentile(v[m], 90):4.1f} {np.median(vt[m]):10.1f} "
              f"{np.median(steer[m]):11.2f} {100 * (brk[m] > 0).mean():9.1f} {w[k]:7.2f}")
    print(f"perturbed frames {100 * pert.mean():.1f} %; |lateral error| median {np.median(lat[~pert]):.2f} m clean, "
          f"{np.median(lat[pert]):.2f} m perturbed, max {lat.max():.2f} m")
    print(f"wheel over the edge (margin < 0): {100 * (marg < 0).mean():.1f} % of frames; car centre off the road: "
          f"{100 * (np.array([r['teacher']['centre_dist'] for r in allr]) > np.array([r['track']['road_width'] / 2 for r in allr])).mean():.2f} %")
    by_surf = defaultdict(lambda: np.zeros(len(STATES)))
    for p in per_circuit.values():
        by_surf[p["surface"]] += np.array(p["state_counts"])
    print("per surface (% of that surface's frames):")
    for s_, cnt in sorted(by_surf.items()):
        print(f"  {s_:>9} {int(cnt.sum()):6d} fr  " + " ".join(f"{STATES[k][:6]} {100 * cnt[k] / cnt.sum():4.1f}" for k in range(len(STATES))))
    val = val_split(circuits)
    print(f"proposed validation circuits (first of each surface): {val} = "
          f"{sum(per_circuit[c]['frames'] for c in val)} frames")

    report = {"split": args.split, "circuits": per_circuit, "frames": len(allr), "state_counts": counts.tolist(),
              "states": list(STATES), "class_weights": [round(float(x), 4) for x in w], "val_circuits": val,
              "fails": n_fail}
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    plots(circuits, root, out, args.preview, 0)
    print(f"plots + report.json: {out}")
    if n_fail:
        print(f"{n_fail} FAILURES")
        sys.exit(1)


if __name__ == "__main__":
    main()
