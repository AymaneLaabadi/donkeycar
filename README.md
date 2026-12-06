# DonkeyCar road segmentation

Two packages in one project:

* **`donkey_seg_datagen`**: manual-driving data collector for the DonkeyCar Unity sim fork with the
  segmentation camera (see `sdsandbox/docs/SEGMENTATION.md`). You drive; every saved sample is
  the RGB **exactly as the car camera sends it** (the received `image` bytes, written verbatim) and
  the **drivable-road mask of the same frame** (single-channel uint8 PNG, 0 background / 1 road).
* **`donkey_seg_train`**: training side. Cached data pipeline with online augmentation and PyTorch
  DataLoaders, models, training loop, evaluation and a live test in the sim.
* **`donkey_seg_drive`**: learned driver on top of the segmentation (section 4): a teacher on generated tracks,
  DriveNet (mask -> steering, road state, target speed) and a speed LSTM (throttle, brake).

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
    teacher_data/                        teacher recordings for the driver (git-ignored)
    datasets/                            balanced dataset manifests (git-ignored)
    cache_drive/                         driver caches + SegNet mask bank (git-ignored, safe to delete)
    runs/  runs_drive/  runs_lstm/       trained SegNet / DriveNet / LSTM runs (git-ignored)
    out/                                 plots, live frame logs (out/live_traces/) (git-ignored)
    src/donkey_seg_datagen/              collector
    src/donkey_seg_train/                training
    src/donkey_seg_drive/                learned driver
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

**Extra training data** (`data.extra_train` in `train.yaml`): teacher recordings in the teacher layout, e.g.
`{root: teacher_data, split: train, every: 4}` (driving, every 4th frame) and `{root: teacher_data, split: wander,
every: 1}` (wander mode). Cached as `cache_v2/extra_<root>_<split>_e<every>/`, augmented like the train circuits;
frames of the val circuits are always dropped, and val / test / eval stay the manual data. A `plan.json` without
manual frames (the `wander` plan) is skipped by the cache step.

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

**Clutter, highlights, blur.** Generated scenes have empty surroundings; `circuit_launch` and `roboracingleague_1`
have roofs, walls and furniture. Step 0 of the augmentation (`clutter_p`) pastes a procedural roof, walls along the
horizon and props on the floor (random colour, bank texture, subtle scattered noise), roof/walls on background
pixels only; a prop may cover the road (`prop_on_road_p`), the mask then becomes background there (DriveNet sets it
to 0: the teacher never avoided obstacles). `highlight_p` brightens soft polygons (lights, reflections), `blur_p`
applies a light box blur. Preview: `out/seg_check/preview_clutter.png`.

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

## 4. Learned driver (`donkey_seg_drive`)

Replaces the earlier geometric driver (mask -> BEV corridor -> min-curvature QP -> pure pursuit; kept in the git
history, commit `311208b`) with a learned one:

```
RGB -> SegNet (frozen, step 3) -> road mask -> DriveNet (CNN) -> steering + road-state class + target speed
                                   state probabilities + target speed + speed (sequence) -> LSTM -> throttle, brake
```

* Labels come from a **teacher**: an expert driver on a raceline computed from the generated track's geometry, with
  steering perturbations so the data contains recoveries (the label is always the teacher's correction).
* Training data: generated tracks only. Test: unseen generated seeds + the 4 existing scenes (closed loop).
* "Nothing deterministic" applies at inference; any deterministic piece that stays is flagged and decided explicitly.

Kept from the geometric driver: `calibrate.py` (camera, steering/understeer, throttle table, grip, braking ->
`drive_calib.json`), `control.py` (curvature -> steering, speed -> throttle/brake; teacher only), `scoring.py`
(lap scoring from ground truth), `session.py` (circuit loading / CLI), `geometry.py` (camera model, curvature,
telemetry units: **the sim divides speed/position by 8**, `to_world` converts).

```
python -m donkey_seg_drive.calibrate        # once per sim build / camera -> drive_calib.json (dsg-calibrate)
python -m donkey_seg_drive.raceline --seeds 700001 700003        # teacher raceline + plots -> out/raceline/
python -m donkey_seg_drive.raceline --split train --no-plot      # summary over every train circuit
python -m donkey_seg_drive.raceline --seeds 700001 --check-sim   # offline nodes == sim nodes? (starts the sim)
python -m donkey_seg_drive.states --seeds 700001 700003          # road-state label maps -> out/states/
python -m donkey_seg_drive.states --split train --no-plot        # class balance (by time = frames, and distance)
python -m donkey_seg_drive.teacher --seed 700001 --laps 3 --no-record   # watch the teacher (sim), lap times
python -m donkey_seg_drive.teacher --split train                 # record teacher_data/train/ (38 circuits)
python -m donkey_seg_drive.teacher --split wander --wander       # SEGMENTATION data, teacher_data/wander/ (150 circuits)
python -m donkey_seg_drive.data_check --split train [--deep]     # integrity + label stats -> out/teacher_check/
python -m donkey_seg_drive.drive_data --split train              # cache_drive/train/ (decoded frames + labels)
python -m donkey_seg_drive.train_drivenet                        # DriveNet -> runs_drive/<time>_drivenet_pred_k1/
python -m donkey_seg_drive.train_drivenet --eval runs_drive/<run>   # re-evaluate (val circuits)
python -m donkey_seg_drive.live_drivenet --scene warren --speed 12      # the model steers (sim), latest run
python -m donkey_seg_drive.live_drivenet --seed 700001 --mode shadow    # teacher drives, model predicts alongside
python -m donkey_seg_drive.train_drivenet --small               # 160 k-parameter DriveNet (used for the results)
python -m donkey_seg_drive.train_lstm                            # speed LSTM on the latest DriveNet -> runs_lstm/
python -m donkey_seg_drive.train_lstm --eval runs_lstm/<run>     # re-evaluate (val circuits)
python -m donkey_seg_drive.live_drivenet --scene warren --lstm          # fully learned: DriveNet steers, LSTM throttle/brake
python -m donkey_seg_drive.live_drivenet --seed 700001 --mode shadow --lstm   # LSTM vs teacher throttle / brake
```

**Step 2, teacher raceline** (`track.py`, `raceline.py`). Track geometry comes offline from the seed
(`sdsandbox/tools/trackgen_ref.py`, the Python twin of the sim's generator; the sim shifts node 0 to the start
position). Line: minimum-curvature QP over the closed track, inside the road minus car half width + `margin`,
reweighted for node spacing and curvature peaks (IRLS toward min-max curvature + a smoothness term). Speed: grip limit + steering reach (calibrated understeer), then
traction / braking passes inside the friction ellipse, scaled by `aggression`. Settings: `raceline:` in
`src/donkey_seg_drive/config.py`. Tracks whose corners are tighter than full lock (~5.9 m radius) on a narrow road
cannot be followed at the margin: there the margin drops to 0 locally (`relax_window`); what is still tighter than
full lock is reported as `infeasible` samples (speed = `v_crawl`). On the train plan only `gen_s196815` and
`gen_s337499` (4 m wide, 4.2-4.4 m hairpins) stay infeasible: no line through them is drivable.

**Step 3, road-state labels** (`states.py`). Single label per position, describing the road (centreline) over the
next `lookahead` m: `straight, fast_corner, medium_corner, tight_corner, chicane, corner_exit`. Corners are runs of
|curvature| > 1/`r_straight` turning >= `min_turn_deg`; radius >= `r_fast` = fast, < `r_tight` = tight; two
directions in view = chicane; past the apex with nothing else in view = corner_exit. Settings: `states:` in
`config.py`.

**Step 4, teacher** (`teacher.py`). Drives the raceline in the sim: pose from telemetry (heading from yaw, referenced
to the track direction at every reset and checked against the direction of motion), path tracking = raceline
curvature feedforward + lateral / heading error feedback (gains from `lookahead`), from a pose predicted
`latency_s` ahead with the measured yaw rate; speed = raceline speed -> throttle feedforward + PI / brake.
Perturbation bursts (`teacher.perturb`) offset the EXECUTED steering / throttle; the labels are the clean teacher
command. Off the road or stuck -> `reset_car` and a new episode. Recorded per circuit in
`teacher_data/<split>/<circuit_id>/`: `images/`, `masks/` (sim mask), `meta.jsonl` (`label` = steering, throttle,
brake, state, v_target; `exec`; `perturb`; `episode` / `step` for LSTM sequences; telemetry in world units; teacher
diagnostics), `raceline.json`, `states.json`, `track_info.json`, `summary.json`. A circuit is written to
`<id>.partial/` and renamed when complete; rerunning `--split` skips finished circuits. `exclude_seeds` drops
the two undrivable tracks.

**Wander mode** (`teacher.py --wander`, `teacher.wander`): segmentation data with the views the generated data
lacked (the car outside the road, looking across / away from the track: what broke `roboracingleague_1`). The
followed line is the raceline shifted by a random lateral offset (half the time 0.5-4 m beyond an edge), look-away
bursts replace the steering, speed x 0.6 (6-22 m/s), every 3rd frame recorded. Split `wander` in
`data_generation_config.yaml` (150 seeds in [500000, 700000), surface / edge colour / centre line balanced). Wander
circuits are marked `mode: wander` and never enter the DriveNet / LSTM cache.

**Close road segments** (sim build of 2026-11-28; sdsandbox `docs/SEGMENTATION.md` "Close road segments"). gen_track
overrides `layout: folded` (parallel legs, out-and-back hairpins, serpentines), `min_gap` (0.3-3 m between the
edges of non-neighbouring parts), `max_gap`, `min_radius` (2-15 m; 6.5 = drivable at full lock, ~5.9 m). Without
them every existing seed is unchanged. Splits `folded` (40 teacher-driving tracks, seeds 720000-800000) and
`folded_wander` (100 wander tracks, 800000-900000) in `data_generation_config.yaml` use them through the new
per-split `overrides:` (a list = round-robin). The teacher starts its raceline / centreline searches at node 0 and
searches locally (a global nearest point could snap to the neighbouring segment), and skips (SKIPPED.json) a circuit
whose raceline is tighter than full lock (`teacher.max_infeasible`); the raceline falls back to the centreline where
its optimised line pinches a > 180 deg turn below the centreline's radius (`raceline.centre_band`). DriveNet trains on
several teacher splits (`drivenet.splits`, validation on the circuits of the first).

**Balanced dataset v2** (`dataset.yaml`, `python -m donkey_seg_datagen.balanced [--check]`; recollected from scratch
2026-11-29). 7 equal cells: 3 track types (classic, folded = close segments, wide = 18-28 m roads; all with
`min_radius: 6.5`) x 2 teacher scenarios (driving incl. perturbation recoveries, wander), 20 tracks per surface family
per cell (16 train + 4 val, split BY TRACK), 143 frames per track; plus a hand-recorded scene cell:
`roboracingleague_1` + `circuit_launch`, 5 720 train frames per scene (`scenes_train`) and 1 430 val frames from a
separate session (`scenes_val`). Total 80 080 train + 20 020 val frames. **Changed rule:** those two scenes are now
segmentation training / validation data; the unseen test is `mini_monaco` + `warren` (split `eval`). DriveNet / LSTM
stay on teacher data (the driving cells' tracks; `drive.yaml drivenet.manifest`). Segmentation: `train.yaml
data.manifest`; evaluate reports per surface and per cell.

**Step 5, data check** (`data_check.py`): FAIL on missing files / broken sequences / bad labels, WARN on dropped
telemetry and resets; label statistics per road state, class weights, validation split (first circuit per surface).

**Step 6, DriveNet** (`drive_data.py`, `drivenet.py`, `train_drivenet.py`). RGB -> frozen SegNet
(`drivenet.segnet_run`) -> road probability -> DriveNet (5 conv + 2 FC, ~1 M params, sky rows cropped, speed
concatenated) -> steering (tanh, MSE) + road state (6 classes, class-weighted CE). Augmentation = the segmentation
training's appearance pipeline + hflip (steering negated), applied before SegNet so DriveNet learns on imperfect
masks; no geometric warp. `--input gt` (sim mask) and `--stack k` are ablations. Split by circuit (5 val circuits).

*Target speed head* (`drivenet.model.vt_head`, loss weight `vt_loss_weight`): a third output regresses the teacher's
raceline target speed from the trunk features ONLY (no speed input: the teacher's target is close to its current
speed, so a head that sees the speed copies it). The raceline target falls in the braking zone before a corner and is
lower for a hairpin than for a medium corner: the anticipation the 6 road states lack. Without it, the LSTM met a
hairpin at the end of `mini_monaco`'s start straight as "medium_corner" until ~0.4 s before the wall at 35 m/s.
Runs trained before this head keep loading (2 outputs).

*Mask bank* (`drivenet.mask_bank`): the augmentation costs ~15 ms of CPU per frame, and the frozen SegNet + DriveNet
~0.2 ms of GPU, so the live pipeline left the GPU idle (~430 s / epoch).
- **How it works:** SegNet's masks are computed once, for the clean frames and for 4 augmented draws of each train frame
  (~25 min, ~15 GB in `cache_drive/<cache>/maskbank_<key>/`). Training only reads them; the flip is applied at training
  time, with the steering negated.
- **Rebuild:** a new SegNet run or new augmentation settings build a new bank, and the old one is removed.
- **LSTM:** its features come from the same bank.
- **Back to the live pipeline:** `mask_bank: {variants: 0}`.
- **DriveNet size:** `--small` (~160 k params) and `--width-mult 0.5` (~80 k); the default is ~0.96 M, almost all in the
  first FC layer.

**Step 7, speed LSTM** (`speed_lstm.py`, `train_lstm.py`, `lstm_replay.py`). Per frame: DriveNet's 6 state
probabilities + its target speed (`vt`) + the speed (+ `|steering|` with `steer`) -> Linear -> LSTM (64) -> throttle,
brake (sigmoid) and the teacher's target speed (auxiliary, shown only). ~25 k params. Labels: the teacher's clean
throttle / brake. Inputs are the frozen SegNet + DriveNet outputs, computed once per DriveNet run
(`<run>/lstm_features_*.npz`, clean + augmented frames); same cache and val circuits as the DriveNet run. Trained on
5 s windows (burn-in 1 s); live inference re-runs the last 5 s from a zero state every frame, exactly as trained
(~0.5 ms). Teacher braking frames are weighted x2 (`brake_weight`; x5 made it brake ~1.7x as often as the teacher in
corners). Settings: `lstm:` in `src/donkey_seg_drive/config.py`.

* **Closed-loop training (DAgger, `lstm.dagger`).** Trained on the teacher's trajectory only, the LSTM never sees its
  own mistakes; driving, its own speed feeds back (too slow in a corner -> a state it never saw -> slower still: tight
  corners at 0.67 of the teacher's speed). After the teacher epochs, 4 rounds: the LSTM drives a replay of the train
  sequences, the teacher's speed controller labels every step at the model's own speed, the rollouts join the training
  set. Training time only; the LSTM drives alone.
* **Replay** (`lstm_replay.py`, no sim): position along a recorded sequence, the road seen there = the teacher frame
  at the same distance, longitudinal car model fitted on the teacher data (the teacher's own controller replayed
  through it: lap time within 0.1 %). Evaluation reports it as `closed_loop`: lap time / teacher's, speed per road
  state / teacher's, overspeed at corner entries. best.pt = the round with the lowest closed-loop speed error.
* **Evaluation** (`eval.json`): throttle / brake / target-speed MAE, braking per road state (teacher vs model), brake
  onset timing (on time / late / missed), per surface, the closed-loop replay; `curves.png`, `traces.png`.
* Ablations: `--inputs state speed` (no target speed), `--inputs speed` (no road state), `--inputs state_gt speed`
  (the teacher's true state), `--speed-input head` (speed at the output head only), `--brake-weight`,
  `--dagger-rounds 0`.

**Live** (`live_drivenet.py`): `--lstm [RUN]` drives with DriveNet's steering and the LSTM's throttle / brake.
*Launch* (deterministic, `live.launch_s`): after a standstill (start, reset) full throttle for 1 s or until 5 m/s,
then the LSTM; `--launch-s 0` turns it off. Every drive-mode run writes a frame log (speed, steering, road-state
probabilities, target speed, LSTM and sent commands, position) to `out/live_traces/<time>_<scene>_drive.csv`, written
as it goes, so it survives a crash.

**Known limitation, `circuit_launch`.** The sim labels the whole hall floor as road there; the track is only the
yellow centre line and low barriers, which the mask does not contain. DriveNet sees an almost uniform road mask and
cannot tell where the track turns: after the roundabout it steers ~0 and hits the barrier (SegNet is right: IoU 0.99
against the sim mask on recorded frames). Fixing it needs the track itself in DriveNet's input (e.g. a centre-line /
lane-marking channel), not more training.

## Label caveats (SEGMENTATION.md)

* Fisheye is not supported (the mask is undistorted).
* Start lines are labelled as their whole quad.
* Road = from the outer edge of one boundary line to the outer edge of the other, lines included; centre
  lines and the start line are road. On carpet tracks the mask covers the whole track between the tapes.
* `imageb` (second camera) has no mask; `img_d = 1` does not affect the mask.
