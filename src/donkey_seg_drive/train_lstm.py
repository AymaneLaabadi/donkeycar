"""Train / evaluate the speed LSTM (DriveNet state probabilities + speed -> throttle, brake).

    python -m donkey_seg_drive.train_lstm                              # latest DriveNet run -> runs_lstm/<time>_lstm_.../
    python -m donkey_seg_drive.train_lstm --drivenet runs_drive/<run>
    python -m donkey_seg_drive.train_lstm --inputs state speed steer   # + |DriveNet steering|
    python -m donkey_seg_drive.train_lstm --inputs speed               # ablation: no road state (what does it add?)
    python -m donkey_seg_drive.train_lstm --inputs state_gt speed      # ablation: teacher's TRUE state (DriveNet's cost)
    python -m donkey_seg_drive.train_lstm --eval runs_lstm/<run>       # re-evaluate a run

Data: the DriveNet run's cache and its train / val circuits (with a manifest: the balanced dataset's driving
tracks), so the LSTM is validated on tracks neither network has seen. The inputs are the frozen SegNet + DriveNet
outputs, computed once per DriveNet run (speed_lstm.drivenet_features). Labels: the teacher's clean throttle, brake
and target speed.

Loss per scored frame: w * ((throttle error)^2 + (brake error)^2) + vtarget_weight * (v_target error / 10 m/s)^2,
w = brake_weight where the teacher brakes, else 1. AdamW, warm-up + cosine, best epoch = lowest val loss.

Evaluation (val circuits, clean features, the live sliding-window inference): throttle / brake / v_target MAE,
brake detection (brake > 0.075 for both; the teacher brakes with >= 0.15), per road state and per surface
-> <run>/eval.json, curves.png, traces.png (a few val sequences: teacher vs model over time).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from .config import load_config
from .drive_data import DriveCache
from .lstm_replay import closed_loop, fit_plant, load_calib, report_closed_loop, rollout
from .speed_lstm import (VT_NORM, LstmWindows, SeqWindows, build_lstm, collate, drivenet_features, feature_matrix,
                         sequences, sliding_predict)
from .states import STATE_COLOURS, STATES
from .train_drivenet import lr_at

BRAKE_ON = 0.075                  # teacher brake is 0 or >= kb * brake_deadband = 0.15


def latest_drivenet(out_dir: str) -> Path:
    runs = sorted(p for p in Path(out_dir).glob("*_drivenet_*") if (p / "best.pt").exists())
    if not runs:
        raise SystemExit(f"no trained DriveNet in {out_dir}: run  python -m donkey_seg_drive.train_drivenet")
    return runs[-1]


def load_data(lc: dict, drivenet_run: Path, device, need_aug: bool, log=print):
    """-> cache, train idx, val idx, [clean features (, augmented features)], augmented-valid mask."""
    ck = torch.load(drivenet_run / "best.pt", map_location="cpu")
    cache = DriveCache(ck["cache"])
    val = ck["val_circuits"]
    lab = cache.lab
    mk = lambda d: feature_matrix(lc["inputs"], d["probs"], lab["state"], lab["speed"], d["steer"], lc["speed_scale"],
                                  d.get("vt"))
    uses_net = any(k in lc["inputs"] for k in ("state", "steer", "vt"))
    if uses_net:
        clean = drivenet_features(drivenet_run, device, False, log=log)
        feats = [mk(clean)]
    else:                                            # no DriveNet input (ablation): nothing to compute
        z = {"probs": np.zeros((len(cache), len(STATES)), np.float32), "steer": np.zeros(len(cache), np.float32)}
        feats = [mk(z)]
    aug_valid = None
    if need_aug and uses_net:
        aug = drivenet_features(drivenet_run, device, True, log=log)
        feats.append(mk(aug))
        aug_valid = aug["valid"]
    return cache, cache.indices(exclude=val), cache.indices(val), feats, aug_valid, val


def frame_loss(th, br, vt, y, lc: dict):
    """Per-frame loss (torch or numpy alike)."""
    w = 1.0 + (lc["brake_weight"] - 1.0) * (y[..., 1] > 0)
    return w * ((th - y[..., 0]) ** 2 + (br - y[..., 1]) ** 2) + lc["vtarget_weight"] * ((vt - y[..., 2]) / VT_NORM) ** 2


def predict_val(model, feats: np.ndarray, lab: dict, idx: np.ndarray, window: int, device) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window predictions over every val sequence -> (frame indices, N x 3)."""
    ii, pp = [], []
    for seq in sequences(lab, idx):
        ii.append(seq)
        pp.append(sliding_predict(model, feats[seq], window, device))
    return np.concatenate(ii), np.concatenate(pp)


def brake_onsets(i: np.ndarray, p: np.ndarray, lab: dict, max_lag: int = 20) -> dict:
    """Timing of the model's braking at every teacher brake onset (teacher brake rises above BRAKE_ON, with 1 s of
    history before): lag = first model braking frame within +-max_lag frames minus the onset (frames, 20 Hz).
    The anticipation that matters when the LSTM drives: nobody else brakes first then."""
    pos = {int(f): k for k, f in enumerate(i)}
    lags = []
    for s in sequences(lab, i):
        tb = lab["brake"][s] > BRAKE_ON
        pb = p[[pos[int(f)] for f in s], 1] > BRAKE_ON
        for o in np.flatnonzero(tb[1:] & ~tb[:-1]) + 1:
            if o < max_lag or o + max_lag >= len(s):
                continue
            w = np.flatnonzero(pb[o - max_lag:o + max_lag + 1]) - max_lag
            lags.append(int(w[np.argmin(np.abs(w))]) if len(w) else None)
    hit = np.array([x for x in lags if x is not None])
    if not lags:
        return {"onsets": 0}
    return {"onsets": len(lags), "missed": round(1 - len(hit) / len(lags), 3),
            "median_lag_ms": float(np.median(hit) * 50) if len(hit) else None,
            "on_time": round(float((hit <= 0).sum() / len(lags)), 3),
            "late_100ms": round(float((hit >= 2).sum() / len(lags)), 3)}


def metrics(i: np.ndarray, p: np.ndarray, lab: dict, lc: dict, surfaces: list[str]) -> dict:
    y = np.stack([lab["throttle"][i], lab["brake"][i], lab["v_target"][i]], 1)
    err = np.abs(p - y)
    tb, pb = y[:, 1] > BRAKE_ON, p[:, 1] > BRAKE_ON
    rec = float((tb & pb).sum() / max(tb.sum(), 1))
    prec = float((tb & pb).sum() / max(pb.sum(), 1))
    st, surf = lab["state"][i], lab["surface"][i]
    res = {"loss": float(frame_loss(p[:, 0], p[:, 1], p[:, 2], y, lc).mean()), "frames": int(len(i)),
           "throttle_mae": float(err[:, 0].mean()), "brake_mae": float(err[:, 1].mean()),
           "vtarget_mae": float(err[:, 2].mean()),
           "brake": {"teacher_share": round(float(tb.mean()), 4), "model_share": round(float(pb.mean()), 4),
                     "recall": round(rec, 4), "precision": round(prec, 4),
                     "f1": round(2 * rec * prec / max(rec + prec, 1e-9), 4),
                     "mae_on_teacher_brake": round(float(err[tb, 1].mean()), 4) if tb.any() else None},
           "onsets": brake_onsets(i, p, lab),
           "per_state": {STATES[k]: {"n": int((st == k).sum()),
                                     "throttle_mae": round(float(err[st == k, 0].mean()), 4),
                                     "throttle_teacher": round(float(y[st == k, 0].mean()), 3),
                                     "throttle_model": round(float(p[st == k, 0].mean()), 3),
                                     "brake_teacher": round(float(y[st == k, 1].mean()), 3),
                                     "brake_model": round(float(p[st == k, 1].mean()), 3),
                                     "braking_teacher": round(float(tb[st == k].mean()), 3),
                                     "braking_model": round(float(pb[st == k].mean()), 3),
                                     "vtarget_teacher": round(float(y[st == k, 2].mean()), 2),
                                     "vtarget_model": round(float(p[st == k, 2].mean()), 2)}
                         for k in range(len(STATES)) if (st == k).any()},
           "per_surface": {surfaces[s]: {"n": int((surf == s).sum()),
                                         "throttle_mae": round(float(err[surf == s, 0].mean()), 4),
                                         "vtarget_mae": round(float(err[surf == s, 2].mean()), 3)}
                           for s in np.unique(surf)}}
    return res


def plots(run: Path, log_rows: list[dict], i: np.ndarray, p: np.ndarray, lab: dict, n_traces: int = 3) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if log_rows:
        ep = [r["epoch"] for r in log_rows]
        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        axs[0].plot(ep, [r["train_loss"] for r in log_rows], label="train")
        axs[0].plot(ep, [r["val_loss"] for r in log_rows], label="val")
        axs[0].set_title("loss")
        axs[0].legend()
        axs[1].plot(ep, [r["val_throttle_mae"] for r in log_rows], label="throttle")
        axs[1].plot(ep, [r["val_brake_mae"] for r in log_rows], label="brake")
        axs[1].set_title("val MAE")
        axs[1].legend()
        axs[2].plot(ep, [r["val_vtarget_mae"] for r in log_rows])
        axs[2].set_title("val target-speed MAE (m/s, auxiliary)")
        for a in axs:
            a.grid(alpha=0.3)
            a.set_xlabel("epoch")
        fig.tight_layout()
        fig.savefig(run / "curves.png", dpi=110)
        plt.close(fig)
    # traces: the longest val sequences of different circuits
    pos = {int(f): k for k, f in enumerate(i)}
    seqs, seen = [], set()
    for s in sorted(sequences(lab, i), key=len, reverse=True):
        c = int(lab["circuit"][s[0]])
        if c not in seen:
            seen.add(c)
            seqs.append(s[:600])
        if len(seqs) == n_traces:
            break
    if not seqs:
        return
    fig, axs = plt.subplots(3 * len(seqs), 1, figsize=(14, 3.2 * 3 * len(seqs)), sharex=False)
    for r, s in enumerate(seqs):
        t = np.arange(len(s)) / 20.0
        q = p[[pos[int(f)] for f in s]]
        st = lab["state"][s]
        a0, a1, a2 = axs[3 * r], axs[3 * r + 1], axs[3 * r + 2]
        for a in (a0, a1, a2):                       # teacher road state as background colour
            edges = np.flatnonzero(np.diff(st)) + 1
            for lo, hi in zip(np.r_[0, edges], np.r_[edges, len(s)]):
                a.axvspan(t[lo], t[hi - 1] + 0.05, color=STATE_COLOURS[st[lo]], alpha=0.15, lw=0)
            a.grid(alpha=0.3)
        a0.plot(t, lab["speed"][s], "k", lw=1, label="speed")
        a0.plot(t, lab["v_target"][s], "b", lw=1, label="teacher v_target")
        a0.plot(t, q[:, 2], "r", lw=1, label="model v_target")
        a0.set_ylabel("m/s")
        a0.legend(loc="upper right", fontsize=8)
        a0.set_title(f"val sequence {r + 1} (background: teacher road state)", fontsize=9)
        a1.plot(t, lab["throttle"][s], "b", lw=1, label="teacher")
        a1.plot(t, q[:, 0], "r", lw=1, label="model")
        a1.set_ylabel("throttle")
        a1.legend(loc="upper right", fontsize=8)
        a2.plot(t, lab["brake"][s], "b", lw=1, label="teacher")
        a2.plot(t, q[:, 1], "r", lw=1, label="model")
        a2.set_ylabel("brake")
        a2.set_xlabel("s")
    fig.tight_layout()
    fig.savefig(run / "traces.png", dpi=90)
    plt.close(fig)


def report(ev: dict, log=print) -> None:
    b = ev["brake"]
    log(f"val ({ev['frames']} frames, epoch {ev.get('epoch')}): throttle MAE {ev['throttle_mae']:.4f}  brake MAE "
        f"{ev['brake_mae']:.4f}  v_target MAE {ev['vtarget_mae']:.2f} m/s | brake: teacher {100 * b['teacher_share']:.1f} "
        f"% of frames, model {100 * b['model_share']:.1f} %, recall {b['recall']:.2f}, precision {b['precision']:.2f}")
    o = ev.get("onsets", {})
    if o.get("onsets"):
        log(f"  brake onsets ({o['onsets']}): model brakes on time (no later than the teacher) {100 * o['on_time']:.0f} %,"
            f" >= 100 ms late {100 * o['late_100ms']:.0f} %, missed (+-1 s) {100 * o['missed']:.0f} %, median lag "
            f"{o['median_lag_ms']:+.0f} ms")
    log(f"  {'state':>14} {'n':>6}  thr MAE  thr teacher/model  brk teacher/model  braking % teacher/model  "
        f"v_target teacher/model")
    for k, v in ev["per_state"].items():
        bt, bm = v.get("braking_teacher", float("nan")), v.get("braking_model", float("nan"))
        log(f"  {k:>14} {v['n']:6d}  {v['throttle_mae']:.3f}    {v['throttle_teacher']:.2f} / {v['throttle_model']:.2f}"
            f"        {v['brake_teacher']:.3f} / {v['brake_model']:.3f}      {100 * bt:5.1f} / {100 * bm:5.1f}"
            f"            {v['vtarget_teacher']:5.1f} / {v['vtarget_model']:5.1f}")
    for k, v in ev["per_surface"].items():
        log(f"  {k:>14} {v['n']:6d}  throttle MAE {v['throttle_mae']:.4f}  v_target MAE {v['vtarget_mae']:.2f}")


def evaluate_run(run: Path, device, log=print) -> dict:
    ck = torch.load(run / "best.pt", map_location=device)
    lc = ck["cfg"]
    cache, _, va_idx, feats, _, val = load_data(lc, Path(ck["drivenet_run"]), device, False, log)
    model = build_lstm(lc).to(device)
    model.load_state_dict(ck["model"])
    i, p = predict_val(model, feats[0], cache.lab, va_idx, lc["window"], device)
    ev = metrics(i, p, cache.lab, lc, cache.info["surfaces"])
    ev.update(epoch=ck["epoch"], inputs=lc["inputs"], drivenet_run=ck["drivenet_run"], val_circuits=val,
              dagger_round=ck.get("dagger_round"))
    ev["closed_loop"] = closed_loop(model, lc, cache.lab, va_idx, feats[0], device, fit_plant(cache.lab))
    (run / "eval.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")
    log_rows = list(csv.DictReader((run / "log.csv").open())) if (run / "log.csv").exists() else []
    plots(run, [{k: float(v) for k, v in r.items() if k != "phase"} for r in log_rows], i, p, cache.lab)
    report(ev, log)
    report_closed_loop(ev["closed_loop"], log)
    log(f"-> {run / 'eval.json'}, curves.png, traces.png")
    return ev


def train(lc: dict, drivenet_run: Path, device, limit_batches: int | None = None, control: dict | None = None) -> Path:
    """control: {"control": cfg["control"], "calib_file": ...} (the teacher's speed controller, for DAgger)."""
    torch.manual_seed(lc["seed"])
    np.random.seed(lc["seed"])
    cache, tr_idx, va_idx, feats, aug_valid, val = load_data(lc, drivenet_run, device, lc["aug_features"])
    lab = cache.lab
    ds = LstmWindows(lab, tr_idx, feats, aug_valid, lc["window"], lc["burn_in"], lc["stride"], lc["aug_p"])
    dl = DataLoader(ds, batch_size=lc["batch_size"], shuffle=True, drop_last=True, num_workers=lc["num_workers"],
                    collate_fn=collate)
    model = build_lstm(lc).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    name = f"{time.strftime('%Y%m%d-%H%M%S')}_lstm_{'+'.join(lc['inputs'])}"
    if lc.get("speed_input", "seq") == "head" and "speed" in lc["inputs"]:
        name += "_vhead"
    name += f"_bw{lc['brake_weight']:g}"
    if int((lc.get("dagger") or {}).get("rounds", 0)) > 0:
        name += f"_dagger{lc['dagger']['rounds']}"
    run = Path(lc["out_dir"]) / name
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"lstm": lc, "drivenet_run": str(drivenet_run), "val_circuits": val,
                                                 "train_frames": int(len(tr_idx)), "val_frames": int(len(va_idx)),
                                                 "train_windows": len(ds), "cache": str(cache.root)}, indent=1),
                                     encoding="utf-8")
    print(f"run {run}\n  DriveNet {drivenet_run.name}; inputs {lc['inputs']}; {n_par / 1e3:.1f} k params\n"
          f"  train {len(tr_idx)} frames ({len(ds)} windows of {lc['window']}) / val {len(va_idx)} frames "
          f"({len(val)} circuits)" + ("; augmented features in " + f"{100 * lc['aug_p']:.0f} % of windows"
                                      if len(feats) > 1 else ""))
    opt = torch.optim.AdamW(model.parameters(), lr=lc["lr"], weight_decay=lc["weight_decay"])
    best, log_rows = float("inf"), []

    def run_epochs(dl, sched: dict, phase: str, ep0: int) -> None:
        """sched: lr / epochs / warmup_epochs of this phase. Teacher phase: best.pt = lowest val loss."""
        nonlocal best
        n_b = min(limit_batches, len(dl)) if limit_batches else len(dl)
        for e in range(1, sched["epochs"] + 1):
            ep = ep0 + e
            model.train()
            t0, tot, k = time.time(), 0.0, 0
            for b, batch in enumerate(dl):
                if b >= n_b:
                    break
                for g in opt.param_groups:
                    g["lr"] = lr_at(e - 1 + b / n_b, sched)
                x, y, sc = batch["x"].to(device), batch["y"].to(device), batch["score"].to(device)
                th, br, vt = model(x)
                loss = (frame_loss(th, br, vt, y, lc) * sc).sum() / sc.sum().clamp(min=1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += float(loss.detach())
                k += 1
            i, p = predict_val(model, feats[0], lab, va_idx, lc["window"], device)
            ev = metrics(i, p, lab, lc, cache.info["surfaces"])
            row = {"epoch": ep, "phase": phase, "lr": opt.param_groups[0]["lr"], "train_loss": tot / max(k, 1),
                   "val_loss": ev["loss"], "val_throttle_mae": ev["throttle_mae"], "val_brake_mae": ev["brake_mae"],
                   "val_vtarget_mae": ev["vtarget_mae"], "val_brake_f1": ev["brake"]["f1"],
                   "time_s": round(time.time() - t0, 1)}
            log_rows.append(row)
            with open(run / "log.csv", "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(row))
                wr.writeheader()
                wr.writerows(log_rows)
            ck = checkpoint(ep, ev)
            torch.save(ck, run / "last.pt")
            tag = ""
            if phase == "teacher" and ev["loss"] < best:
                best = ev["loss"]
                torch.save(ck, run / "best.pt")
                tag = " *"
            print(f"epoch {ep:3d} {phase:>8}  train {row['train_loss']:.4f}  val {ev['loss']:.4f}  throttle MAE "
                  f"{ev['throttle_mae']:.4f}  brake MAE {ev['brake_mae']:.4f} (F1 {ev['brake']['f1']:.2f})  v_target "
                  f"MAE {ev['vtarget_mae']:.2f}  ({row['time_s']:.0f} s){tag}", flush=True)

    def checkpoint(ep: int, ev: dict, **extra) -> dict:
        return {"model": model.state_dict(), "cfg": lc, "epoch": ep, "drivenet_run": str(drivenet_run),
                "val_circuits": val, "val": {k_: ev[k_] for k_ in ("loss", "throttle_mae", "brake_mae", "vtarget_mae")},
                **extra}

    run_epochs(dl, lc, "teacher", 0)
    dg = lc.get("dagger") or {}
    if int(dg.get("rounds", 0)) <= 0 or limit_batches:
        return run
    # DAgger (lstm_replay): the model drives the replay on the TRAIN sequences, the teacher's controller labels
    # what it should have done at the model's own speed; the rollouts join the training set, round after round.
    # best.pt = the round with the lowest closed-loop speed error on the val sequences (round 0 = teacher phase).
    coef = fit_plant(lab)
    calib = load_calib(control["calib_file"])
    ck = torch.load(run / "best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    cl = closed_loop(model, lc, lab, va_idx, feats[0], device, coef)
    print(f"DAgger round 0 (teacher data only, epoch {ck['epoch']}):")
    report_closed_loop(cl)
    ck["closed_loop"], ck["dagger_round"] = cl, 0
    torch.save(ck, run / "best.pt")
    best_cl, ep0, rounds_log = cl["speed_err"], lc["epochs"], [{"round": 0, **cl}]
    rng = np.random.default_rng(lc["seed"])
    tr_seqs = [s_ for s_ in sequences(lab, tr_idx) if len(s_) >= lc["burn_in"] + 10]
    agg: list = []
    sched = {"lr": lc["lr"] * float(dg["lr_factor"]), "epochs": int(dg["epochs"]), "warmup_epochs": 0}
    for r in range(1, int(dg["rounds"]) + 1):
        fl = [feats[1] if len(feats) > 1 and rng.random() < lc["aug_p"] and aug_valid[s_].all() else feats[0]
              for s_ in tr_seqs]
        t0 = time.time()
        ro = rollout(model, lc, lab, tr_seqs, fl, device, coef, control["control"], calib)
        agg += [(o["x"], o["y"]) for o in ro]
        ds_r = SeqWindows(agg, lc["window"], lc["burn_in"], lc["stride"])
        dl_r = DataLoader(ConcatDataset([ds, ds_r]), batch_size=lc["batch_size"], shuffle=True, drop_last=True,
                          num_workers=lc["num_workers"], collate_fn=collate)
        n_steps = sum(len(o["frames"]) for o in ro)
        print(f"DAgger round {r}: {len(ro)} rollouts, {n_steps} steps (x{n_steps / sum(map(len, tr_seqs)):.2f} of "
              f"the teacher's), {len(ds_r)} rollout windows in total ({time.time() - t0:.0f} s)", flush=True)
        run_epochs(dl_r, sched, f"dagger{r}", ep0)
        ep0 += sched["epochs"]
        cl = closed_loop(model, lc, lab, va_idx, feats[0], device, coef)
        report_closed_loop(cl)
        rounds_log.append({"round": r, **cl})
        if cl["speed_err"] < best_cl:
            best_cl = cl["speed_err"]
            i, p = predict_val(model, feats[0], lab, va_idx, lc["window"], device)
            torch.save(checkpoint(ep0, metrics(i, p, lab, lc, cache.info["surfaces"]), closed_loop=cl,
                                  dagger_round=r), run / "best.pt")
            print(f"  -> best.pt (round {r})")
    (run / "dagger.json").write_text(json.dumps(rounds_log, indent=1), encoding="utf-8")
    return run


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="drive.yaml")
    ap.add_argument("--drivenet", help="runs_drive/<run> (default lstm.drivenet_run, else the latest)")
    ap.add_argument("--inputs", nargs="+", choices=["state", "state_gt", "speed", "steer", "vt"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--window", type=int)
    ap.add_argument("--speed-input", choices=["head", "seq"], help="speed at the output head or in the sequence")
    ap.add_argument("--brake-weight", type=float, help="loss weight of the teacher's braking frames")
    ap.add_argument("--dagger-rounds", type=int, help="closed-loop DAgger rounds after the teacher phase (0 = off)")
    ap.add_argument("--no-aug-features", action="store_true")
    ap.add_argument("--features-only", action="store_true", help="only compute / refresh the DriveNet features")
    ap.add_argument("--limit-batches", type=int, help="smoke test: this many batches per epoch")
    ap.add_argument("--eval", metavar="RUN", help="only evaluate this run's best.pt on its val circuits")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    lc = cfg["lstm"]
    for k in ("inputs", "epochs", "batch_size", "window", "speed_input", "brake_weight"):
        if getattr(args, k) is not None:
            lc[k] = getattr(args, k)
    if args.no_aug_features:
        lc["aug_features"] = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.eval:
        evaluate_run(Path(args.eval), device)
        return
    drivenet_run = Path(args.drivenet or lc["drivenet_run"] or latest_drivenet(cfg["drivenet"]["out_dir"])).resolve()
    if args.features_only:
        drivenet_features(drivenet_run, device, False)
        if lc["aug_features"]:
            drivenet_features(drivenet_run, device, True)
        return
    if args.dagger_rounds is not None:
        lc["dagger"]["rounds"] = args.dagger_rounds
    run = train(lc, drivenet_run, device, args.limit_batches,
                {"control": cfg["control"], "calib_file": cfg["calib_file"]})
    evaluate_run(run, device)


if __name__ == "__main__":
    main()
