# scripts/cameras/

Rendered webcam frames, to measure how the ball detector (`rig/cameras/ball_detector.py`) really errs, and to fit
the detector-error model in `catch/cam_env.py` to that instead of to guesses. Plan: `docs/plans/camera_sim_to_real.md`.

| Script | What |
|---|---|
| `make_render_jobs.py` | Recorded throws (`scripts/eval/record_catches.py`) -> `jobs.jsonl`: per webcam frame the true camera, ball and arm-link poses, plus the arm and cup meshes |
| `render_scenes.py` | Renders the jobs in random rooms from CC0 Poly Haven assets (BlenderProc, CPU): motion blur, rolling shutter, auto exposure, noise, white balance, JPEG q80 -> `frames/` + `labels.jsonl`. About 14 s per 1080p frame on 16 threads |
| `detector_errors.py` | Runs a ball detector on the labelled frames and fits `cam_env`'s detector-error model to it -> `runs/eval/detector_<set>.json`: the colour detector by default, the learned one with `--net` |
| `ball_net.py` | The learned ball detector: a ~180k-parameter heatmap CNN trained on rendered frames (whole rooms held out), with the colour detector's `detect()` -> `runs/ball_net/<name>/` |

Data sets live in `runs/camera_data/<set>/` (git-ignored, mirrored on Hugging Face). Only fitted numbers and
summaries are committed, in `runs/eval/`.

## Formats

`jobs.jsonl`, one line per frame and camera:

| Field | What |
|---|---|
| `throw`, `frame`, `cam` | throw index in the record, running frame number, camera 0/1 |
| `t` | exposure start, s after release |
| `K` | 3x3 intrinsics of the 1920x1080 image |
| `cam_pose` | 4x4 world-from-camera, OpenCV axes (x right, y down, z forward) |
| `exposure`, `readout` | s; row v starts exposing at `t + v / 1080 * readout` |
| `ball`, `ball_vel` | world position and velocity at `t` (gravity alone is accurate to 0.3 mm over one frame) |
| `uvr` | true detector-frame centre and radius in px, computed as `cam_env` does (mid-exposure, the ball's row time) |
| `links` | `{body: 4x4 world pose}` at mid-frame for `base_link` ... `flange_link` and `cup` |

`labels.jsonl` (every rendered or composited set): the job fields plus `visible` (share of the ball's pixels not
hidden), `blur_px` (streak length) and `image` (`frames/<frame>_<cam>.jpg`).

## Commands

```bash
# 64 throws of the current best, then the jobs (CPU, ~5 min)
JAX_PLATFORMS=cpu python scripts/eval/record_catches.py --run star_spec3_s --catcher star \
    --design design/star/designs/r3_best.json --tracker magnus --seed 2024 --n 64 --tag r3cam
JAX_PLATFORMS=cpu python scripts/cameras/make_render_jobs.py --records runs/catch_records/star_spec3_s_r3cam.npz \
    --design design/star/designs/r3_best.json --out runs/camera_data/synth_r3

# render every 2nd frame of 32 throws (~960 frames, ~3.7 h on 16 CPU threads; keep the GPU for training)
.venv-blenderproc/bin/blenderproc run --custom-blender-path .cache/blender/blender-4.2.1-linux-x64 \
    scripts/cameras/render_scenes.py runs/camera_data/synth_r3 --throws 0:32 --every 2
```
