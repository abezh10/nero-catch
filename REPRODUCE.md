# Reproducing nero-catch on another computer

Two copies of this project exist:

| Where | What it holds |
|---|---|
| GitHub `abezh10/nero-catch` | Code, models, catcher STLs, sysid data, design and evaluation logs, gallery, launch scripts, and each training run's config, metrics, log and best policy. |
| Hugging Face `abzhong/nero-catch` | Everything above **plus** what git leaves out: every training checkpoint (`runs/rl/<run>/params_*.pkl` other than `params_best.pkl`), the AgileX URDF/meshes (`models/third_party/`), all videos, recorded throws (`runs/catch_records/*.npz`; `python scripts/eval/record_catches.py` remakes the default one) and generated legacy design scenes (`design/legacy/gen/`). This is the complete copy. |

## 1. Get the files

Full copy (recommended):
```bash
pip install -U "huggingface_hub[hf_xet]"
hf auth login                                   # a token with read access to the repo
hf download abzhong/nero-catch --local-dir nero-catch
```
That copy has no git history. To work with git, clone and then lay the Hugging Face-only files over the clone:
```bash
git clone https://github.com/abezh10/nero-catch && cd nero-catch
hf download abzhong/nero-catch --local-dir . --include "models/third_party/*" --include "runs/rl/star_spec3_s/*"   # add what you need
```
The AgileX URDF alone also comes from `git clone https://github.com/agilexrobotics/agx_arm_urdf models/third_party/agx_arm_urdf`.

## 2. Environment

Machines: `env/system.txt`. All results so far came from a desktop with an RTX 2080 Super eGPU; work continues on a laptop
with an RTX 5070 Ti (12 GB). Both run WSL2 Ubuntu 24.04, Python 3.12, JAX 0.12.1 / MuJoCo 4.0.1 / Brax 0.14.2.
On Windows, everything runs inside WSL2. Install the normal Windows NVIDIA driver only, with no driver inside WSL.

```bash
sudo apt install -y python3-venv python3-pip git libegl1 libgl1-mesa-dri   # system-wide, once
bash env/setup.sh         # .venv/ in the repo: exact versions from requirements.txt, CUDA included
bash env/setup.sh cad     # optional: .venv-cad/, CadQuery, only for exporting legacy hood designs to STEP
source .venv/bin/activate
```

Every `*.sh` script finds the project root from its own location (override with `NERO_ROOT=/path/to/nero-catch`).
The launchers activate `.venv/` themselves. Video files are written with the ffmpeg that `imageio-ffmpeg` bundles, so no system ffmpeg is needed.

Rendering in WSL uses software GL: `MUJOCO_GL=egl GALLIUM_DRIVER=llvmpipe`.
**Do not** use `GALLIUM_DRIVER=d3d12`; on the old machine the Intel iGPU driver crashed Windows. It hasn't been tried on the new laptop.

## 3. Pipeline

| Step | Command | Notes |
|---|---|---|
| Build MuJoCo models from URDF + catcher STLs | `python models/build_model.py v2t` | needs `models/third_party/`; writes `models/` (already included). With no argument it rebuilds every catcher, including `nero_catcher_v3.xml`, the arm template the design tools copy. The star-cup template is `python design/star/star_build.py --template` |
| Sanity check: ball drop into catcher | `python scripts/physics/drop_test.py` | |
| Train the current best policy (GPU) | `RUN=star_spec3b_s bash launch/train/star_spec3_s.sh` | one launcher per run, `launch/train/<run>.sh`; output in `runs/rl/<run>/`. Without `RUN=` it would write `star_spec3_s`, and it refuses to overwrite a finished run (`OVERWRITE=1` forces it). Index of runs: `runs/rl/README.md` |
| Run a whole co-design round (GPU, round 3 took ~3 h on the old RTX 2080 Super) | `bash launch/pipelines/chain_round.sh 6` | shape-conditioned training near the r3 cup -> cup search -> specialist -> head-to-head with r3; log in `runs/pipelines/chain_r6.log`. Refuses to overwrite existing rounds |
| Search cup shapes with the policy in the loop | `python scripts/design/star_search.py --help` | winners in `runs/star_search/`, kept ones in `design/star/designs/` |
| Evaluate (CPU is fine) | `python scripts/eval/ceiling_tests.py --catcher star --run star_spec3_s --design design/star/designs/r3_best.json --n 1024 --senses cam --no_reach` | results so far in `runs/eval/` |
| Export a star cup to STL | `python design/star/star_build.py --export design/star/designs/r3_best.json r3_best` | into `design/star/stl/` |
| Watch the best policy catch | `python scripts/viz/star_reel.py --run star_spec3_s --designs design/star/designs/r3_best.json --video runs/rl/star_spec3_s/reel.mp4` | `--n` throws per design; `scripts/viz/watch_policy.py` does the same for pre-star runs (no star cup) |
| Rebuild the gallery | `bash docs/gallery/_build/charts.sh`, `designs.sh`, `videos.sh` | open `docs/gallery/index.html` |

Earlier cup generations (`design/legacy/`, see its README) still run:

| Step | Command | Notes |
|---|---|---|
| Optimize the hooded catcher (CPU) | `bash launch/design/hood_opt_run.sh` | CMA-ES over `design/legacy/hooded_catcher.py`, ~2 h on 12 cores; `hood_opt_resume.sh` continues after an interruption |
| Held-out validation of top designs | `bash launch/design/hood_validate.sh` | 60 unseen throws, realistic contact |
| Export a design to STEP/STL | `.venv-cad/bin/python design/legacy/hood_export_one.py hood_hoodB_3` | into `design/legacy/stl/hood/` |
| Install a design for training | `hood_gen.write_scene(params, "name", models_dir="models")` | then add a mass range in `catch/cam_env.py` |

## 4. Real arm

The webcams and the CAN adapter are attached to Windows, so the rig tools (`rig/cameras/`, `rig/arm/`) run in **Windows
Python**: native USB access is the fastest and most reliable route (passing 1080p60 webcams through to WSL with `usbipd` is not).
The code runs straight from the WSL repo; the Python environment lives on the Windows disk, where imports are fast.
In Windows PowerShell, once: `powershell -ExecutionPolicy Bypass -File \\wsl.localhost\Ubuntu-24.04\home\abzhong\projects\nero-catch\env\setup_windows.ps1`
(Python 3.12 + the packages in `env/requirements-windows.txt`, including AgileX's `pyAgxArm`). Then, in each PowerShell window:
```powershell
cd \\wsl.localhost\Ubuntu-24.04\home\abzhong\projects\nero-catch
$py = "$env:LOCALAPPDATA\nero-catch\venv\Scripts\python.exe"
```

- Camera calibration and ball detection: [`rig/cameras/README.md`](rig/cameras/README.md). Nothing there moves the arm.
- Arm interface (CAN via a gs_usb adapter): `rig/arm/nero_link.py`. System-ID tests, logs and the fitted arm response: [`rig/arm/README.md`](rig/arm/README.md).
  The simulated arm was fitted with a 110 g cup; the round-3 cup is 239 g, so repeat the system ID with the printed cup before trusting the simulation.
