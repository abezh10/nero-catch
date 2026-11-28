# nero-catch

Teach an AgileX Nero 7-DOF arm to catch an underhand-thrown tennis ball (3–5 m) in a rigid 3D-printed cup.
The cup shape and the catching policy were designed together: reinforcement learning (Brax PPO) in MuJoCo/MJX
with realistic webcam sensing, plus a search over cup shapes with the policy in the loop.

**Gallery:** [`gallery/index.html`](gallery/index.html) has designs, training curves, sim-to-real checks and videos.
**Complete copy:** the Hugging Face repo [`abzhong/nero-catch`](https://huggingface.co/abzhong/nero-catch) also holds
every checkpoint, the AgileX URDF and all videos. [`REPRODUCE.md`](REPRODUCE.md) rebuilds everything on another computer.

## Current best (simulation)

| | |
|---|---|
| Cup | round-3 "star" cup, 239 g: `design_opt/stl/star_r3_best_mm.stl` (design code `design_opt/star_designs/r3_best.json`) |
| Policy | `runs/rl/star_spec3_s/params_best.pkl` (fine-tuned for that cup only) |
| Sensing | two 1080p webcams at 60 fps, 1.2 m apart, ~1.2 m behind the arm, portrait |
| Catch rate | **86.4%** of throws under full realism; **90.1%** with good calibration + ball detection (perfect sensing: 90.6%) |

Tried and not better: arm cushioning (the arm can't "give" fast enough), internal ribs, smoother walls, a wider camera
baseline, a third camera.

## Folder map

| Folder | What's in it |
|---|---|
| `catch/` | The library: environments (`cam_env.py` = webcam env used for everything current), throws, star-cup geometry, trainer (`train_mjx.py`) |
| `scripts/` | Command-line tools grouped by job: `eval/`, `design/`, `physics/`, `viz/`, `checks/`, `train/` (see [`scripts/README.md`](scripts/README.md)) |
| `launch/` | Shell launchers for long jobs: `train/` (one per training run), `pipelines/` (chained runs), `eval/` (sweeps, videos) |
| `runs/` | Outputs only: `rl/<run>/` (config, metrics, log, best policy), `star_search/` (cup-search logs), `ceiling/` |
| `design_opt/` | Cup design: star-cup builder, design codes, printable STLs, figures, logs; older parametric/hooded optimizers |
| `models/` | Generated MuJoCo scenes (`scene_<catcher>.xml`) and meshes |
| `assets/` | Source CAD for the user-designed catchers |
| `tools/` | Model building (`build_model.py`, `hooded_catcher.py`) and the Hugging Face mirror sync (`hf_sync.py`) |
| `real/` | Real-rig camera tools: ball detector, lens + camera-pose calibration ([`real/README.md`](real/README.md)) |
| `sysid/` | Real-arm interface (`nero_link.py`, CAN) and system-identification logs and fits |
| `gallery/` | Static results website and the scripts that build it (`_build/`) |
| `research/` | Notes: related work, non-parametric design ideas |
| `env/` | Frozen Python environments and the reference machine description |
| `archive/` | One-off command files kept for the record; not needed to reproduce anything |
| `third_party/` | AgileX URDF + meshes (not in git; on Hugging Face, or `git clone https://github.com/agilexrobotics/agx_arm_urdf third_party/agx_arm_urdf`) |

## Common commands (WSL, `source ~/venvs/catch/bin/activate`, from the repo root)

```bash
# evaluate the best system on 1024 realistic throws (CPU is fine, ~10 min)
JAX_PLATFORMS=cpu python scripts/eval/ceiling_tests.py --catcher star --run star_spec3_s \
    --design design_opt/star_designs/r3_best.json --n 1024 --senses cam --no_reach
# what the two webcams see
python scripts/viz/camera_view.py
# train the specialist policy again (GPU, hours)
bash launch/train/train_gpu_star_spec3_s.sh
# search cup shapes with the policy in the loop (GPU)
python scripts/design/star_search.py --help
```

Setup (WSL2, venvs, GPU driver, rendering) is in [`REPRODUCE.md`](REPRODUCE.md). Render with
`MUJOCO_GL=egl GALLIUM_DRIVER=llvmpipe`; never `GALLIUM_DRIVER=d3d12` (it crashed Windows on the reference laptop).

## Moving to the real arm

1. Print the r3 cup; drop-test a ball into it to check the simulated bounce.
2. Mount the two webcams firmly (one bar or weighted tripods), 1.2 m apart; tape-measure the lens-to-lens distance.
3. Calibrate and tune the detector: follow [`real/README.md`](real/README.md). Nothing there moves the arm.

Still to build: an LED test that measures each camera's latency, and the live catching program
(cameras → detector → tracker → policy → arm commands at 100 Hz).
