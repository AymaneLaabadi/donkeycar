# DonkeyCar road segmentation

Two packages in one project:

* **`donkey_seg_datagen`**: manual-driving data collector for the DonkeyCar Unity sim fork with the
  segmentation camera (see `sdsandbox/docs/SEGMENTATION.md`). You drive; every saved sample is
  the RGB **exactly as the car camera sends it** (the received `image` bytes, written verbatim) and
  the **drivable-road mask of the same frame** (single-channel uint8 PNG, 0 background / 1 road).
* **`donkey_seg_train`**: training side. Cached data pipeline with online augmentation and PyTorch
  DataLoaders, models, training loop, evaluation and a live test in the sim.

**Data roles.** Training data comes **only from generated tracks** (`gen_track`), balanced over the five
surface families. A separate **evaluation set** is collected from the four labelled existing scenes
(`mini_monaco`, `warren`, `circuit_launch`, `roboracingleague_1`); it is **never used for training**.

## Layout

```
DonkeyCar Project/
  Builds/DonkeySimWin/donkey_sim.exe     the sim build (sim.exe_path: ../Builds/DonkeySimWin/donkey_sim.exe)
  gym-donkeycar/                         local clone of gym-donkeycar 1.3.1 (optional)
  sdsandbox/                             sim source
  DonkeyCar/                             this repo
    data_generation_config.yaml          collector config
    train.yaml                           training config (overrides only)
    generated_data_v2/                   collected frames, current sim build (git-ignored)
    generated_data/                      old build's frames: archive, not resumable (see below)
    cache_v2/                            prepared training data for generated_data_v2 (safe to delete)
    cache/                               prepared data of the old archive (used by the old runs/)
    src/donkey_seg_datagen/              collector
    src/donkey_seg_train/                training
```

## Install

```
uv sync --extra torch    # everything (torch is needed for donkey_seg_train)
uv sync                  # collector only: numpy, pillow, pyyaml, pygame-ce, gym-donkeycar 1.3.1
```

gym-donkeycar 1.3.x is not on PyPI, so `pyproject.toml` pulls it from GitHub (pinned commit,
see `[tool.uv.sources]`). Plain `pip install -e .` ignores that section; with pip, install
gym-donkeycar from the local clone first (`pip install -e ../gym-donkeycar`).
On Windows the PyPI torch wheel is CPU-only; for a GPU, point torch at the CUDA wheel index.

Prefix the commands below with `uv run` (or activate `.venv`).

## 1. Collect data

Extended telemetry must be ON in the sim (default). If the collector says `cte`/`pos_x` are missing:
sim main menu, settings panel, tick `extendedTelemetry`, press Save.

```
python -m donkey_seg_datagen.collect --split train      # drive; rerun the same command to resume
python -m donkey_seg_datagen.collect --split test       # later, independently
python -m donkey_seg_datagen.collect --split eval       # the 4 existing scenes (evaluation only)
python -m donkey_seg_datagen.verify                     # all splits (or --split train)
python -m donkey_seg_datagen.preview --split train -n 16
python -m donkey_seg_datagen.preview --by surface -n 4  # one row per surface family + one per eval scene
```

(`dsg-collect`, `dsg-verify`, `dsg-preview` do the same.) The config defaults to
`data_generation_config.yaml`; pass `--config other.yaml` for another one. `verify` and `preview` default
`--root` to that config's `output.dir`. Relative paths in the config (`output.dir`, `sim.exe_path`) are
resolved against the YAML's folder, so moving the project folder does not break them. With
`sim.launch: auto` the collector uses a sim already listening on host:port, otherwise it starts
`sim.exe_path` and closes it at the end.

### Keys

| key | action |
|---|---|
| arrows / WASD | steer, throttle / reverse (smoothed) |
| gamepad | left stick X steer, RT throttle, LT brake |
| SPACE | start / pause recording (each circuit starts **paused**) |
| R | `reset_car`, then discard frames for `discard_s` |
| BACKSPACE | delete the frames saved in the last 3 s (after a crash) |
| M | mask overlay on / off (40 % green) |
| N | skip this circuit (Y to confirm); it is marked `SKIPPED.json` and not revisited |
| ESC | save and quit; rerun to continue |

The panel shows circuit k/N, track (seed or scene), for generated tracks the look (`surface/variant`,
edge colour, centre line), saved/target frames, speed and recording state (REC / PAUSED / DISCARD).
When a circuit reaches its target the car brakes, "done" is shown, and the next circuit is loaded.
On eval scenes the banner asks for one whole lap on the normal racing line; on `circuit_launch` and
`roboracingleague_1` it reminds you that the track is defined by the tape lines (`circuit_launch` is
~13 m wide, so `|cte|` is often > 2 m while still on the track).

### Splits and how the plan is drawn

| split | kind | circuits | role |
|---|---|---|---|
| `train` | `generated` | 40 × 300 frames, seeds [100000, 500000), 8 per surface family | training (+ 5 held-out val circuits) |
| `test` | `generated` | 10 × 100 frames, seeds [900000, 1000000), 2 per surface family | unseen generated tracks (in-distribution generalisation) |
| `eval` | `scenes` | `mini_monaco`, `warren`, `circuit_launch`, `roboracingleague_1`, 250 frames each | out-of-distribution evaluation, **never trained on** |

Counts live in `data_generation_config.yaml` (many short circuits give more look variety than a few long
ones). At the first run of a split the full plan is drawn and saved as `generated_data_v2/<split>/plan.json`;
later runs reuse that file (delete it to redraw).

* **`kind: generated`**: `circuits` unique `gen_track` seeds from `seed_range`, drawn with
  `random.Random(plan_seed)`. Seed ranges of generated splits must not overlap (checked at load time and by
  verify), so a seed is never reused. With `stratify: [surface]` the surfaces are assigned round-robin over a
  shuffled list of `asphalt, concrete, dirt, sand, carpet`, so each family gets `circuits / 5` circuits (±1).
  The forced value is stored as `"overrides": {"surface": "carpet"}` and sent with `gen_track`; variant,
  colours, centre line, ground, layout and width still come from the seed (forcing one value never changes
  the others). `stratify` may also list `edge_color` and `centre_mode` (independent round-robins).
* **`kind: scenes`**: one circuit per listed scene, in config order; the scenes must come from `eval_scenes`.

A circuit entry has `index, type, id, seed, scene, frames, frame_step, overrides` and `seen_in_train: false`
(no scene is ever in train now; the field is kept for `donkey_seg_train`).

### Recording rules

* Frames are discarded for `sim.discard_s` (1.0 s) after `load_scene`, `gen_track` and `reset_car`.
* A frame is saved only while recording is on, at least `frame_step` telemetry frames after the
  previous save, with `hit == "none"` and `speed >= 0.3`.
* `image_seg` is checked for every frame (G = B = 0, values within {0,1}); a violation stops the collector.
* The camera (`camera:` in data_generation_config.yaml) is sent with `cam_config` on every circuit;
  `fish_eye_*` must be 0. Size and encoding of the received image are checked against it.
* Asynchronous mode only; `step_mode synchronous` is never sent (it freezes this fork).
* The first `gen_track` reply of a run must have the new-build keys (`surface`, `surface_variant`,
  `edge_color`, `corners`), otherwise the collector stops with "old simulator build"; every forced override
  must show up in `track_info`.

### Output

```
generated_data_v2/<split>/plan.json
generated_data_v2/<split>/manifest.json                   config, sim exe, git hash, runs, frame counts
generated_data_v2/<split>/<circuit_id>/images/000123.png  verbatim sim bytes (.jpg if img_enc: JPG)
                                      /masks/000123.png   L-mode {0,1}
                                      /meta.jsonl         one row per saved frame
                                      /track_info.json    generated tracks only (the sim's gen_track reply)
                                      /SKIPPED.json       only if skipped with N
generated_data_v2/_logs/                                  Unity log if the collector started the sim
```

`circuit_id` is `gen_s<seed>` or the scene name. A meta row has `frame`, file names, `split`,
`circuit_id/index/type`, `seed`, `scene`, **`track`**, `telemetry_seq`, `sim_time`, `wall_time`, all
telemetry except images, the `control` in effect when the frame was produced, `road_frac`, and
`seen_in_train` (always false). `track` is the look of the circuit, which makes per-surface metrics possible:

```
"track": {"surface": "carpet", "surface_variant": "carpet_weave", "edge_color": "yellow", "centre_mode": "dashed",
          "centre_color": "green", "ground": "carpet", "road_width": 11.5, "corners": 9}
"track": {"scene": "warren"}                                                          (eval scenes)
```

**Resume.** A frame exists if and only if its meta row exists. On restart, image/mask files without a
row are deleted and numbering continues. A generated circuit is rebuilt with the same seed and overrides,
and its `track_info.hash` must match the saved one (the hash covers nodes and all parameters), otherwise
the collector stops.

### Verify and preview

`verify` fails on: missing/invalid files and masks (as before); a started generated circuit without
`track_info.json`, without the new keys or with `ok != true`; a `track_info` seed different from the plan;
a forced override that `track_info` does not show; meta `track` != `track_info`; a non-generated circuit in a
generated split, a scene outside `eval_scenes` in a scenes split, **any eval scene in train or test**; a seed
used twice. It reports per split the circuits and frames by `surface`, `surface_variant`, `edge_color`,
`centre_mode` and `ground` (counts + %), min/median/max of `road_width`, `corners` and `length`, frames per
eval scene, and the road-fraction histogram. It warns (no FAIL) if a surface family has 0 or fewer than 2
circuits in train. An old-layout `plan.json` (no `kind`) gets the file checks only.

`preview --by surface -n N` draws N random frames per surface family and per eval scene (RGB | overlay,
captioned with the look) into `preview_by_surface.png`.

### What changed vs. the old data

* New simulator build (`Builds/DonkeySimWin`; `Builds/Segmentation` is obsolete). `gen_track` has a new
  layout algorithm and a new look, so **every seed builds a different track and every `track_info.hash`
  changed**.
* `generated_data/` (old build; train mixed generated tracks with `generated_track` / `mini_monaco` /
  `mountain_track`) is kept as an **archive**. It cannot be resumed with the new build (the collector refuses
  its `plan.json`); new data goes to `generated_data_v2/`. The old `runs/` and `cache/` still work with it.
* `existing_scenes` and `p_generated` are gone (the config rejects them with a message): training never mixes
  in scenes; the four labelled scenes form the separate `eval` split. `generated_track` and `mountain_track`
  are no longer used.

## 2. Prepare training data

```
python -m donkey_seg_train.data.prepare                # Steps 1-3, cached: reruns are no-ops (dsg-prepare)
python -m donkey_seg_train.data.prepare --force        # rebuild everything (--only cache|textures|materialize)
python -m donkey_seg_train.data.preview --bench 2000   # <cache_dir>/preview_augment.png + samples/s (dsg-preview-aug)
python -m donkey_seg_train.data.preview --surface carpet   # carpet frames only
```

| step | module | output | what |
|---|---|---|---|
| 1 | `data/cache.py` | `cache_v2/<split>/images.npy, masks.npy, meta.jsonl, info.json` | every split with a `plan.json` (train, test, eval): decode every PNG once into uint8 arrays read through a memory map; rebuilt automatically when more frames are collected. The slim meta carries `surface, surface_variant, edge_color, centre_mode, ground, scene` |
| 2 | `data/textures.py` | `cache_v2/textures/` | 128 procedural noise textures for the background augmentation |
| 3 | `data/materialize.py` | `cache_v2/train_aug<K>/` | optional (`materialize.copies > 0`): K fixed augmented copies; online augmentation is the default |

Settings live in `train.yaml` (overrides only; defaults are in `src/donkey_seg_train/config.py` and
`AugmentConfig` in `data/augment.py`; an unknown key is an error).

**Splits.** `train` = train circuits minus `data.val_circuits`, augmented online every epoch.
`val` = the held-out circuits, never augmented. `val_circuits: auto_per_surface` (default) holds out the
first train circuit of each surface family in `plan.json` order (5 circuits; a family with a single circuit
is not held out); a list of circuit ids also works. The split is **by circuit**: consecutive frames are
near-duplicates, so a random frame split would measure memorisation. `test` = unseen generated tracks,
`eval` = the four existing scenes; both never augmented. With the default plan: 10500 train / 1500 val /
1000 test / 1000 eval frames.

**Augmentation** (`data/augment.py`, torch RNG only so every worker differs): geometry on image + mask
(hflip, small shift/rotate/scale; out-of-frame pixels get mask 255 = ignore), then appearance on the
image only (background noise texture, shadows, colour/gamma/hue, rare gray/channel shuffle, sensor
noise, cutout). A flipped frame has `steering` negated in its meta.

**Carpet rule.** On carpet tracks road and floor are the same carpet and only the tape lines separate
them. Texturing the background there would teach the shortcut "textured = not road", so samples whose
`surface` is in `augment.background_skip_surfaces` (default `[carpet]`) never get background noise. All
other augmentations are unchanged (the random draw still happens, so the rest of the pipeline is identical).

## 3. Train and evaluate (PyTorch)

```
python -m donkey_seg_train.train                                  # runs/<time>_<model>_aug/
python -m donkey_seg_train.evaluate --run runs/<run>              # val / test / eval: overall, per surface, per scene
python -m donkey_seg_train.live --run runs/<run> --list           # eval scenes + train/test seeds
python -m donkey_seg_train.live --run runs/<run> --scene warren   # live test on an eval scene
python -m donkey_seg_train.live --run runs/<run> --seed 777777 --surface carpet   # any seed, optional look overrides
```

At the end of training, `best.pt` is scored on `test` and `eval` (`test.json`, `eval.json`). `evaluate`
reports every split overall, **per surface family** (val, test) and **per eval scene** (eval), and writes
`runs/<run>/eval_report.json`; `--run-data` evaluates on the data the run was trained with instead of the
current `train.yaml`. `seen_in_train` is still a column but always false now.

```python
from donkey_seg_train.config import load_config
from donkey_seg_train.data import build_dataloaders

if __name__ == "__main__":            # required on Windows when num_workers > 0
    loaders = build_dataloaders(load_config("train.yaml"))   # train, val, test, eval
    for img, mask in loaders["train"]:  # img float32 Bx3xHxW in [0,1]; mask int64 BxHxW {0,1,255}
        ...                              # use ignore_index=255 in the loss
```

## 4. Drive from the mask (`donkey_seg_drive`)

The car is driven from the road mask of its own camera only (plus speed and yaw, i.e. wheel odometry and IMU).
The design follows the local-perception MPC driver of Howe et al. 2022 (`docs/2206.15012v2.pdf`, Sec. 3.1.1-3.2),
with pure pursuit instead of MPC:

```
mask (sim image_seg, or the model) -> cleanup -> bird's-eye view -> drivable corridor (smoothed centreline + edges)
   -> minimum-curvature path inside the corridor (safety margin) -> speed profile -> pure pursuit + speed control
```

```
python -m donkey_seg_drive.calibrate                             # once per sim build / camera -> drive_calib.json
python -m donkey_seg_drive.drive --seed 700001 --laps 2          # sim's own mask, live window
python -m donkey_seg_drive.drive --seed 700001 --noise 0.5       # + synthetic segmentation errors
python -m donkey_seg_drive.drive --scene warren --mask model --run runs/<run>
python -m donkey_seg_drive.tune --seeds 700001 700002 --scenes warren --aggression 0.8 1.0   # headless comparison
```

(`dsg-calibrate`, `dsg-drive`, `dsg-tune`.) Settings: `drive.yaml` (overrides only; defaults and comments in
`src/donkey_seg_drive/config.py`). Window keys: ESC quit, R reset, SPACE pause, UP/DOWN aggression, M mask overlay.

| step | module | what |
|---|---|---|
| calibration | `calibrate.py` | camera height/pitch/focal length from the mask of straights of known width (+ vanishing point when yawed); steering curvature per unit and understeer; steady speed per throttle, top speed, braking, lateral grip |
| geometry | `geometry.py` | flat-ground pinhole model, image <-> ground, BEV grid; **telemetry speed/position are divided by 8 by the sim** and converted to world metres here (`to_world`) |
| perception | `perception.py` | threshold + morphological open/close; BEV projection up to 18 m; corridor traced from the car (road connected to the car only, small holes bridged, field-of-view edges never move the centre); robust smooth fit of the centreline and both edges (outlier sections down-weighted, never wider than measured + 0.15 m). Each frame stands alone (a cross-frame BEV memory was tried and made driving worse) |
| planner | `planner.py` | minimum-curvature path inside the corridor minus a margin (car half width + `margin` + speed and distance terms), a small QP; speed = min(grip `sqrt(a_lat/kappa)`, steering reach), backward braking pass from the end of the visible corridor where the car must be slow enough for a `blind_radius` corner. `aggression` scales grip and braking |
| control | `control.py` | pure pursuit with latency compensation (0.10 s measured frame -> effect), a farther preview target for earlier turn-in, understeer inversion + yaw-rate integral; throttle feedforward + PI, brake when too fast; fallback steering toward the road pixels when no corridor can be traced |

**Latency** (measured, GPU): frame -> command 27.5 ms mean (model 15.6 ms, pipeline 10.4 ms), no telemetry frame
skipped at 20 Hz; the steering takes effect on the next frame. At 30-40 m/s the car moves 1.5-2 m between frames,
so the planner never plans beyond what it can see minus the reaction distance.

**Scoring** uses ground truth only for evaluation: laps from `activeNode` (accepted only if >= 70 % of the track
length was driven), and on generated tracks the exact distance to the centreline (`gen_track return_nodes`), giving
the margin between the car's side and the road edge every frame. Results go to `drive_results.jsonl`.

**Results** (sim mask, aggression 1.0, margin 0.4 m, 2 laps each, best flying lap):

| track | lap | mean speed | resets | wheel over edge | min edge margin |
|---|---|---|---|---|---|
| gen 700001 (11.5 m wide, 265 m) | 11.3 s | 22 m/s | 0 | 0 frames | 3.2 m |
| gen 700002 (11.8 m, 205 m) | 8.7 s | 22 m/s | 0 | 0 | 3.0 m |
| gen 700003 (6.0 m, 179 m, tightest radius 4.7 m) | 11.5 s | 14 m/s | 0 | 0 | 0.06 m |
| mini_monaco / warren / circuit_launch / roboracingleague_1 | 26.7 / 17.2 / 23.2 / 43.5 s | 9-23 m/s | 0 | - | - |

With the trained model instead of the sim mask (`runs/20261114-004802_unet_resnet34_aug`, trained on the OLD build's
data): mini_monaco 24.4 s and warren 41.6 s, 0 resets; circuit_launch and roboracingleague_1 fail (the model never
saw tape-on-floor tracks). The driver is only as good as the mask: retrain on `generated_data_v2` (carpet tracks).

With synthetic segmentation errors (`--noise`): 3/3 tracks, 0 resets at noise 0.3 (mean best lap 11.9 s) and 0.6
(12.9 s), against 10.4 s without noise. Car limits (calibrated): top speed 42.7 m/s, grip 56 m/s2, braking 25 m/s2,
minimum turning radius 5.9 m - corners tighter than that on narrow roads are only possible on a wide line.

Not done yet: an MPC controller (Howe et al. found it smoother than single-target steering in hairpins) and the
map-based stage (one practice lap -> track map -> localisation -> whole-lap speed profile, their "MPC++", 15-20 %
faster).

## Label caveats (SEGMENTATION.md)

* Fisheye is not supported (the mask is undistorted).
* Start lines are labelled as their whole quad.
* Road = from the outer edge of one boundary line to the outer edge of the other, lines included; centre
  lines and the start line are road. On carpet tracks the mask covers the whole track between the tapes.
* `imageb` (second camera) has no mask; `img_d = 1` does not affect the mask.
