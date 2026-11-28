# Reproducing nero-catch on another computer

Two copies of this project exist:

| Where | What it holds |
|---|---|
| GitHub `abezh10/nero-catch` | Code, models, catcher STLs, sysid data, design-optimizer logs, gallery, launch scripts, and each training run's config, metrics, log and best policy. |
| Hugging Face `abzhong/nero-catch` | Everything above **plus** what git leaves out: every training checkpoint, the AgileX URDF/meshes (`third_party/`), all videos, and generated design scenes. This is the complete copy. |

## 1. Get the files

Full copy (recommended):
```bash
pip install -U "huggingface_hub[hf_xet]"
hf auth login                                   # a token with read access to the repo
hf download abzhong/nero-catch --local-dir nero-catch
```
Code only: `git clone https://github.com/abezh10/nero-catch`, then
`git clone https://github.com/agilexrobotics/agx_arm_urdf nero-catch/third_party/agx_arm_urdf`.

## 2. Environment

Reference machine: `env/system.txt` (WSL2 Ubuntu 24.04, Python 3.12, RTX 2080 Super, JAX 0.12.1 / MuJoCo 4.0.1 / Brax 0.14.2).
On Windows, everything runs inside WSL2. Install the normal Windows NVIDIA driver only, with no driver inside WSL.

```bash
sudo apt install -y python3-venv python3-pip git ffmpeg libegl1 libgl1-mesa-dri
python3 -m venv ~/venvs/catch && source ~/venvs/catch/bin/activate
pip install -r env/requirements-catch-frozen.txt   # exact versions; or requirements.txt + requirements-gpu.txt for loose ones
deactivate
python3 -m venv ~/venvs/cad && source ~/venvs/cad/bin/activate
pip install -r env/requirements-cad-frozen.txt     # CadQuery, only for exporting catcher STEP/STL
```

Every `*.sh` script finds the project root from its own location (override with `NERO_ROOT=/path/to/nero-catch`).
The scripts expect the venvs at `~/venvs/catch` and `~/venvs/cad`.

Rendering in WSL uses software GL: `MUJOCO_GL=egl GALLIUM_DRIVER=llvmpipe`.
**Do not** use `GALLIUM_DRIVER=d3d12`; on the reference laptop the Intel iGPU driver crashed Windows.

## 3. Pipeline

| Step | Command | Notes |
|---|---|---|
| Build MuJoCo models from URDF + catcher STLs | `python tools/build_model.py` | writes `models/` (already included) |
| Sanity check: ball drop into catcher | `python scripts/physics/drop_test.py` | |
| Train a webcam policy (GPU) | `bash launch/train/train_gpu_v2t_control_s.sh` | any `launch/train/train_gpu_*.sh`; output in `runs/rl/<name>/` |
| Fine-tune on the optimized catcher h1 | `bash launch/train/train_gpu_h1_ft_s.sh` | starts from run C's best policy |
| Watch a policy | `python scripts/viz/watch_policy.py ...` | |
| Optimize the hooded catcher (CPU) | `bash design_opt/launch/hood_opt_run.sh` | CMA-ES over `tools/hooded_catcher.py`, ~2 h on 12 cores; `hood_opt_resume.sh` continues after an interruption |
| Held-out validation of top designs | `bash design_opt/launch/hood_validate.sh` | 60 unseen throws, realistic contact |
| Export a design to STEP/STL | `~/venvs/cad/bin/python design_opt/hood_export_one.py hood_hoodB_3` | into `design_opt/stl/hood/` |
| Install a design for training | `hood_gen.write_scene(params, "name", models_dir="models")` | then add a mass range in `catch/cam_env.py` |
| Rebuild the gallery | `bash gallery/_build/charts.sh`, `designs.sh`, `videos.sh` | open `gallery/index.html` |

## 4. Real arm

The arm interface (CAN via a gs_usb adapter) is in `sysid/nero_link.py`. System-ID logs and the fitted arm response are in `sysid/`.
