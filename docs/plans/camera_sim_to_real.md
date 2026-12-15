# Camera sim-to-real plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** make the simulated webcams fail the way the real ones will, by measuring the real ball detector on realistic
images (open-source 3D scenes now, footage from the real webcams once they're mounted) and fitting the simulator's
detector-error model to what we measure.

**Architecture:** the training simulator never renders images. It projects the ball into each camera and corrupts the
detector's three outputs (u, v, radius in pixels) with a hand-chosen error model (`catch/cam_env.py`, `_sample_cam` and
`_camera_one`). So the gap to close is between that error model and what `rig/cameras/ball_detector.py` actually does
on real frames. We render labelled frames offline (true ball position known), run the real detector on them, measure
its errors, and write the measured numbers back into the error model. Rendering stays out of the RL loop: 4096 arms × 2
cameras × 60 fps can't be rendered fast enough, and isn't needed.

**Tech stack:** BlenderProc (Blender, Python API, GPL-3.0) for rendering; CC0 assets from Poly Haven (HDRI rooms,
textures, models) and ambientCG (materials), both downloadable through BlenderProc; OpenCV for compositing and the
detector; numpy for the fits. Nero meshes from `models/assets/nero/`, cup from `design/star/stl/star_r3_best_mm.stl`.

**Spec:** this file (the design section below). Background: `catch/cam_env.py` docstring, `rig/cameras/README.md`.

## Design

**Why.** The policy only ever sees the tracker's output, and the tracker only sees detections. If real detections are
noisier, drop out more, or lock onto a yellow poster, the 86% in sim won't survive. Today the only image-level check is
`ball_detector.py --sim_test`: MuJoCo renders with a plain background, no arm, no person, no compression.

**Goals.**
- Measure, on realistic frames, how the detector actually behaves: centre and radius error against motion blur and ball
  size, the dropout rate, false detections (and whether they sit in fixed places), and the ball hidden by the cup.
- Replace the guessed constants in `cam_env.py` with measured ones, and add any error the model is missing.
- Re-score `star_spec3_s` under the measured model, and fine-tune it if it drops.

**Non-goals.** End-to-end pixel policies; rendering inside training; photoreal video for its own sake.

**Anti-goal.** Fitting the error model to renders that are cleaner than reality. Renders get the camera's real
defects (motion blur, rolling shutter, MJPG compression, sensor noise, auto white balance off), and the real-plate data
(Task 4) overrides the synthetic numbers wherever they disagree.

**Approaches considered.**
1. *Synthetic scenes from open-source assets (BlenderProc + Poly Haven/ambientCG)*: works today with no hardware, gives
   unlimited variety of rooms and lighting, and the labels are exact. But it's only as real as the assets.
2. *Real background plates + rendered ball*: film the actual room with the actual webcams, then paste a rendered ball
   (with blur, rolling shutter, compression) into that footage at known positions. Closest to the real thing for the
   least work, but needs the cameras mounted and calibrated first.
3. *Gaussian-splat digital twin* of the room (phone capture, gsplat/nerfstudio): new viewpoints of the real room. It's
   only worth it if the cameras will move a lot; the plates from approach 2 already are the exact views.

**Pick:** 1 now, then 2 as soon as the cameras are mounted, with 2's numbers taking priority. Skip 3 unless the camera
placement changes.

## Global constraints

- Rendering and fitting run in WSL. Recording plates runs in Windows Python (`rig/cameras/`), like the other rig tools.
- Render with `MUJOCO_GL=egl GALLIUM_DRIVER=llvmpipe` for anything MuJoCo-rendered; never `GALLIUM_DRIVER=d3d12`.
- Don't render or fit on the GPU while a training run is going. At most one CPU job runs next to training.
- Camera model as in `cam_env.py`: 1920×1080 sensor on its side (portrait), ~70° view, 60 fps, 2 ms exposure, nominal
  mounts at (-1.2, ±0.6, 1.2) m, 1.2 m apart.
- Rendered frames and plates are data: they go in `runs/camera_data/<set>/` (git-ignored; mirrored on Hugging Face).
  Only the fitted numbers and summaries are committed (`runs/eval/`).
- No new label format per script: every data set writes the same `labels.jsonl` (Task 1).
- Verify each task by reading the diff and `python -m py_compile` on changed files (the project has no linter or tests).

## Review focus

- **Ball partly behind the cup or the arm:** the label must carry the visible fraction, and the fit must treat a
  half-hidden ball separately from a fully visible one.
- **Ball at release, next to the thrower's hand and body:** the detector's first lock happens here. Check it doesn't
  lock onto skin or clothing.
- **Static yellow-green objects in view:** false detections that repeat in one place are not the Gaussian 80 px
  outliers the model has now. Report them separately.
- **Very small balls (far away, about 10 px across) and very blurred ones:** the dropout fit must be a function of
  apparent size and blur, not one number.
- **Exposure/white balance drift between plates:** the HSV window is tuned once. Report detection rate per plate so a
  lighting change shows up.

---

### Task 1: Render jobs from simulated throws

**Files:**
- Modify: `scripts/eval/record_catches.py` (add `--save_qpos`: also store arm joint angles `qpos` (n, 260, 7))
- Create: `scripts/cameras/make_render_jobs.py`
- Create: `scripts/cameras/README.md` (what each script does, the label format, the commands)
- Modify: `scripts/README.md` (add the `cameras/` row)

**Interfaces:**
- Produces: `runs/camera_data/<set>/jobs.jsonl`, one line per frame: `{"frame": int, "cam": 0|1, "t": float,
  "K": 3x3, "cam_pose": 4x4 world-from-camera, "exposure": s, "readout": s, "ball": [x,y,z], "ball_vel": [vx,vy,vz],
  "links": {"base_link": 4x4, "link1": 4x4, ..., "cup": 4x4}}`
- Produces: the label format every later task writes, `labels.jsonl`: the job fields plus `"u", "v", "r_px"` (true
  projection), `"visible": float` (share of ball pixels not hidden), `"blur_px": float`, `"image": "frames/<frame>_<cam>.jpg"`

- [ ] **Step 1:** add `--save_qpos` to `record_catches.py` and record 64 throws of `star_spec3_s` on the r3 design.
- [ ] **Step 2:** write `make_render_jobs.py --records <npz> --out runs/camera_data/<set> --frames_per_throw 30
  --seed 0`. Per 60 fps camera frame, it computes link poses with MuJoCo forward kinematics on `models/scene_r3.xml`,
  and the camera poses: nominal mounts plus the same per-throw randomisation as `cam_env._sample_cam` (±15 cm, ±4°,
  focal 64–78° view).
- [ ] **Step 3:** read the diff, `python -m py_compile` both files, and check one job line by eye against
  `scripts/viz/camera_view.py`'s projection for the same frame.
- [ ] **Step 4:** commit: "Add render jobs for camera-data rendering".

### Task 2: Synthetic scenes with open-source assets

**Files:**
- Create: `scripts/cameras/render_scenes.py` (runs inside Blender: `blenderproc run scripts/cameras/render_scenes.py ...`)
- Create: `env/setup_blenderproc.sh` (installs BlenderProc in its own venv, runs `blenderproc download haven` and
  `blenderproc download cc_textures` into `.cache/assets/`)

**Interfaces:**
- Consumes: `jobs.jsonl` from Task 1.
- Produces: `runs/camera_data/synth_<n>/frames/*.jpg` + `labels.jsonl`.

- [ ] **Step 1:** setup script. Check that Cycles renders on the RTX 5070 Ti from WSL (OptiX, then CUDA). If neither
  works, fall back to CPU at 16 samples plus the denoiser, and note the speed in the README.
- [ ] **Step 2:** scene per throw: a random Poly Haven HDRI (indoor ones first) for light and background; a floor and
  2–3 walls with random ambientCG materials; 0–6 random Poly Haven props, some deliberately yellow-green; the Nero +
  r3 cup (STL → OBJ with trimesh) posed from `links`; a tennis ball (yellow-green felt, sheen, seam texture) at
  `ball`; optionally a CC0 MakeHuman figure at the release point with the ball in hand for the first frames.
- [ ] **Step 3:** camera defects, applied in the same script. Blender motion blur over `exposure`. Rolling shutter:
  render the ball layer at 8 times across `readout` and take each band of rows from its own time. Then Gaussian
  sensor noise, a random white-balance offset, and JPEG encoding at quality 80 (MJPG stand-in). Write the true
  (u, v, r_px) and the visible fraction (from Blender's object-index pass) into `labels.jsonl`.
- [ ] **Step 4:** render 64 throws × 30 frames × 2 cameras ≈ 3,800 frames. Spot-check 20 frames by eye: the ball
  looks right and the label circle sits on it.
- [ ] **Step 5:** commit the scripts (not the frames): "Render synthetic webcam frames with open-source assets".

### Task 3: Measure the detector and fit the error model

**Files:**
- Create: `scripts/cameras/detector_errors.py`
- Create: `runs/eval/detector_<set>.json` (fitted numbers) and `runs/eval/detector_<set>.out` (console table)
- Modify: `runs/eval/README.md` (one row per new result)

**Interfaces:**
- Consumes: any `runs/camera_data/<set>/labels.jsonl`.
- Produces: `detector_<set>.json` = `{"sig_c": [lo, hi], "sig_r": [lo, hi], "blur_c": k, "blur_r": k,
  "rbias": [lo, hi], "pdrop": {"by_r_px": [...], "by_blur": [...]}, "p_det_hidden": float, "pout": float,
  "static_false": {"rate": float, "share_of_outliers": float}}`, named like the `cam_env` constants they replace.

- [ ] **Step 1:** run `BallDetector` on every frame twice: with `predict` set to the truth plus 20 px of noise (tracking
  mode), and with no prediction (first lock). Match detections to labels and fit:
  - centre noise = a + b·blur
  - radius bias and noise against ball size
  - dropout against (r_px, blur)
  - detection probability against visible fraction
  - outlier rate, split into repeating-location and random
- [ ] **Step 2:** print the measured values next to what `cam_env.py` assumes now (c_sig_c 0.3–1.5 px, blur 0.15/0.10,
  c_rbias ±0.6 px, c_pdrop 2–15%, p_det 0.3 within 8 cm of the cup, c_pout 1% at ±80 px).
- [ ] **Step 3:** read the diff, `py_compile`, commit: "Measure detector errors on rendered frames".

### Task 4: Real background plates (needs the webcams mounted and calibrated)

**Files:**
- Create: `rig/cameras/record_plates.py` (Windows: records both cameras at 1080p/60 MJPG with manual exposure,
  timestamps per frame)
- Create: `scripts/cameras/composite_plates.py`
- Modify: `scripts/cameras/render_scenes.py` (`--layer_only`: ball and cup only, transparent background, so they can go
  on top of real footage)

- [ ] **Step 1 (you, ~30 min at the rig):** after `calib_intrinsics.py` and `calib_extrinsics.py`, record 3–5 minutes
  per camera: an empty scene; someone walking and making throwing motions without a ball; the arm moving through
  `rig/arm/arm_response.py`; the room lights on and off.
- [ ] **Step 2:** `composite_plates.py --plates <dir> --calib rig/cameras/calib --jobs <jobs.jsonl> --out
  runs/camera_data/plates_<n>`. It renders ball and cup layers with the calibrated cameras, applies the lens distortion
  from the intrinsics, and composites them over plate frames with the same rolling-shutter, noise and JPEG steps as
  Task 2. Labels as in Task 1.
- [ ] **Step 3:** run Task 3's script on the plates. Where plate and synthetic numbers disagree, the plate numbers win.
- [ ] **Step 4:** commit: "Composite rendered balls into real webcam footage".

### Task 5: Put the measured model into the simulator

**Files:**
- Modify: `catch/cam_env.py`. Move the inline constants in `_sample_cam` and `_camera_one` into named module constants
  (`DET_SIG_C`, `DET_BLUR_C`, ...) set from `detector_<set>.json`. If Task 3 found repeating false detections, add 0–2
  fixed "distractor" image points per camera per throw that replace the detection with the measured probability when
  they fall inside the tracker's gate.
- Modify: `runs/eval/README.md`.

- [ ] **Step 1:** make the change. With the old constants, `star_spec3_s` must score the same as before (the 1024-throw
  `ceiling_tests.py` run gives 86.4%).
- [ ] **Step 2:** evaluate `star_spec3_s` under the measured model: `JAX_PLATFORMS=cpu python scripts/eval/ceiling_tests.py
  --n 1024 --senses cam --no_reach` (~10 min CPU). Record it in `runs/eval/`.
- [ ] **Step 3:** if it drops more than 2 points, fine-tune: `RUN=star_spec3_det_s bash launch/train/star_spec3_s.sh` with
  the new model (~1 h GPU), and add the run to `runs/rl/README.md`.
- [ ] **Step 4:** commit: "Use measured detector errors in the webcam simulator".

### Task 6 (only if Task 3/4 shows the HSV detector is the weak link): a learned detector

Trigger: first-lock false positives above 2%, or a dropout rate that the tracker can't ride out (meeting-point error at
0.2 s more than 10 mm worse than now in `scripts/eval/tracker_bench.py`).

- [ ] Train a small heatmap CNN (about 0.5 M parameters, input 960×540 crops around the predicted position plus a
  full-frame low-res pass for first lock) on the Task 2 + Task 4 frames. It has the same output as `BallDetector.detect`,
  so the rest of the pipeline doesn't change. Re-run Tasks 3 and 5 with it.

### Task 7: Real throws, cameras only (no arm or live loop needed)

The simulator is most sensitive to spin (removing it gave +29 points on cup e2) and to camera delay (a fixed 20 ms gave
+7 points), and both ranges are guesses today.

- [ ] **Step 1:** measure each camera's delay and its frame-to-frame jitter with an LED test. Add `rig/cameras/led_latency.py`:
  an LED driven from the same PC, timestamped against frame arrival.
- [ ] **Step 2:** record 50 real underhand throws with both cameras (`record_plates.py`), thrown the way you'd throw at
  the arm.
- [ ] **Step 3:** offline (`scripts/cameras/fit_real_throws.py`), run the detector and tracker on them and fit drag +
  Magnus spin per throw (least squares on the stereo track). Compare against sim:
  - detection rate
  - tracker innovation statistics (NIS)
  - meeting-point error at 0.3/0.2/0.1 s (as in `runs/eval/tracker_bench60*.out`)
  - spin against `SPIN_S` = 0.06
  - release speed and arrival box against `catch/throws.py`
  - delay and jitter against `c_lat` (50–130 ms, no per-frame jitter today)
- [ ] **Step 4:** evaluate `star_spec3_s` zero-shot with the measured values. Retrain only if they fall outside today's
  ranges. Any detector gap goes back into Task 5.

## Time and compute

| Task | Claude | Compute | Needs |
|---|---|---|---|
| 1 Render jobs | ~1 h | ~10 min CPU | — |
| 2 Synthetic scenes | ~2–3 h | asset download ~30 min; ~1 h GPU render (CPU fallback ~8 h) | GPU free of training |
| 3 Fit | ~1 h | minutes | — |
| 4 Real plates | ~2 h | ~1 h | cameras mounted + calibrated; ~30 min of your time |
| 5 Into the simulator | ~1 h | 10 min CPU eval; maybe 1 h GPU fine-tune | — |
| 6 Learned detector | ~3 h | ~1 h GPU | only if triggered |
| 7 Real throws | ~2 h | ~10 min CPU eval | cameras mounted; ~1 h of your time |
