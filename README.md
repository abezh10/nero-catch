# nero-catch

Teach an AgileX Nero 7-DOF arm to catch an underhand-thrown tennis ball (3–5 m) in a rigid 3D-printed cup.
The cup shape and the catching policy were designed together: reinforcement learning (Brax PPO) in MuJoCo/MJX
with realistic webcam sensing, plus a search over cup shapes with the policy in the loop.

**Gallery:** [`gallery/index.html`](gallery/index.html) has designs, training curves, sim-to-real checks and videos. It is a snapshot
from 2026-11-25 and stops before the star cup.
**Complete copy:** the Hugging Face repo [`abzhong/nero-catch`](https://huggingface.co/abzhong/nero-catch) also holds
every checkpoint, the AgileX URDF and all videos. [`REPRODUCE.md`](REPRODUCE.md) rebuilds everything on another computer.

## Current best (simulation)

| | |
|---|---|
| Cup | round-3 "star" cup, 239 g: `design/star/stl/star_r3_best_mm.stl` (design code `design/star/designs/r3_best.json`) |
| Policy | `runs/rl/star_spec3_s/params_best.pkl` (fine-tuned for that cup only) |
| Sensing | two 1080p webcams at 60 fps, 1.2 m apart, ~1.2 m behind the arm, portrait |
| Catch rate | **86.4%** of 1024 throws under full realism (86.3% of 2048 in the head-to-head); **90.1%** with good calibration + ball detection (perfect calibration and detection: 90.6%; a policy given the true ball state: 97.7%, on the round-2 cup) |

Tried and not better: arm cushioning (the arm can't "give" fast enough), internal ribs, smoother walls, a wider camera
baseline, a third camera.

## Folder map

| Folder | What's in it |
|---|---|
| `catch/` | The library: environments (`cam_env.py` = webcam env used for everything current), throws, star-cup geometry, trainer (`train_mjx.py`); `legacy/` = the first CPU env and trainer |
| `scripts/` | Command-line tools grouped by job: `eval/`, `design/`, `physics/`, `viz/`, `checks/`, `train/` (see [`scripts/README.md`](scripts/README.md)) |
| `launch/` | Shell launchers for long jobs: `train/` (one per training run), `pipelines/` (chained runs), `eval/` (sweeps, videos), `design/` (old cup optimizers) |
| `runs/` | Outputs only: `rl/<run>/` (one per training run, [index](runs/rl/README.md)), `eval/` (results behind the numbers above, [index](runs/eval/README.md)), `pipelines/` (chained-job logs), `star_search/` (cup-search logs) |
| `design/` | Cup design: `star/` (current star cup: builder, design codes, printable STLs, figures), `legacy/` (older parametric, hooded, replay and free-form optimizers, [index](design/legacy/README.md)) |
| `models/` | Generated MuJoCo scenes (`scene_<catcher>.xml`, loaded by `--catcher <catcher>`) and meshes ([index](models/README.md)) |
| `assets/` | Source CAD for the user-designed catchers, plus `cup_profile_mm.csv` (a cup's inner radius by height; not read by any current code) |
| `tools/` | Model building (`build_model.py`) and the Hugging Face mirror sync (`hf_sync.py`) |
| `real/` | Real-rig camera tools: ball detector, lens + camera-pose calibration ([`real/README.md`](real/README.md)) |
| `sysid/` | Real-arm interface (`nero_link.py`, CAN) and system-identification logs and fits |
| `gallery/` | Static results website and the scripts that build it (`_build/`) |
| `research/` | Notes: related work, non-parametric design ideas |
| `env/` | `setup.sh` (makes `.venv/` from the root `requirements.txt`), the CadQuery and Windows rig-tool package lists, and the machines used (`system.txt`) |
| `archive/` | One-off command files kept for the record, and the old-path → new-path lists of each reorganisation (`moved_*.txt`) |
| `third_party/` | AgileX URDF + meshes (not in git; on Hugging Face, or `git clone https://github.com/agilexrobotics/agx_arm_urdf third_party/agx_arm_urdf`) |

## Common commands (WSL, from the repo root, after `source .venv/bin/activate`)

```bash
# evaluate the best system on 1024 realistic throws (CPU is fine, ~10 min)
JAX_PLATFORMS=cpu python scripts/eval/ceiling_tests.py --catcher star --run star_spec3_s \
    --design design/star/designs/r3_best.json --n 1024 --senses cam --no_reach
# what the two webcams see
python scripts/viz/camera_view.py
# train the specialist policy again (GPU, hours; overwrites runs/rl/star_spec3_s/, so copy the launcher under a new run name first)
bash launch/train/star_spec3_s.sh
# search cup shapes with the policy in the loop (GPU)
python scripts/design/star_search.py --help
```

Setup (WSL2, `bash env/setup.sh` for the environment, GPU driver, rendering) is in [`REPRODUCE.md`](REPRODUCE.md). Render with
`MUJOCO_GL=egl GALLIUM_DRIVER=llvmpipe`; never `GALLIUM_DRIVER=d3d12` (it crashed Windows on the old machine).

## Moving to the real arm

1. Print the r3 cup; drop-test a ball into it to check the simulated bounce. Then repeat the arm system ID with the printed
   cup (`sysid/arm_response.py`; it moves the arm): the simulated arm was fitted with a 110 g cup, and r3 is 239 g.
2. Mount the two webcams firmly (one bar or weighted tripods), 1.2 m apart; tape-measure the lens-to-lens distance.
3. Calibrate and tune the detector: follow [`real/README.md`](real/README.md). Nothing there moves the arm.

The rig tools run in Windows Python (setup in [`REPRODUCE.md`](REPRODUCE.md#4-real-arm)). Still to build: an LED test that measures each camera's latency, and the live catching program
(cameras → detector → tracker → policy → arm commands at 100 Hz).
