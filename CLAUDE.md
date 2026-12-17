# nero-catch: notes for Claude sessions

Start with `README.md` (current best, folder map). Each main folder has its own README: `runs/rl/` (every training run),
`runs/eval/` (results behind the numbers), `design/`, `models/`, `launch/`, `scripts/`.

## Environment

- Python lives in `.venv/` inside the repo (`bash env/setup.sh`, exact pins in `requirements.txt`). Activate it with
  `source .venv/bin/activate`; the launchers activate it themselves. Machine details: `env/system.txt`.
- WSL2 on a laptop with an RTX 5070 Ti (12 GB; Windows uses ~2.5 GB of it) and 24 GB of RAM in WSL (`.wslconfig`). Launchers reserve 60%
  of GPU memory (`XLA_PYTHON_CLIENT_MEM_FRACTION`). Next to a training run (~6 GB), run at most an evaluation and a
  Blender render, both with `nice` and a high `oom_score_adj` so the kernel kills them first.
- Render with `MUJOCO_GL=egl GALLIUM_DRIVER=llvmpipe`. Never use `GALLIUM_DRIVER=d3d12`.
- Run evaluations on the CPU (`JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=`) so they don't take GPU memory from training.
- The real-rig tools (`rig/cameras/`, `rig/arm/`) run in Windows Python (venv from `env/setup_windows.ps1`), not in WSL. `rig/arm/arm_response.py` moves the arm.

## Conventions

- One training run = `runs/rl/<run>/`, started by `launch/train/<run>.sh`. `RUN=<new name> bash launch/train/<run>.sh`
  trains a copy under a new name; a launcher refuses to overwrite a finished run unless `OVERWRITE=1`. New co-design
  rounds: `bash launch/pipelines/chain_round.sh <N>`. Runs start from each other by path (`--restore runs/rl/<run>/params_best.pkl`).
- The `_s` suffix means stiff (realistic) contact; every current run uses it.
- `--catcher X` loads `models/scene_X.xml`. Star cups also take a design code from `design/star/designs/`
  (`--star_code` in training, `--design` or `--designs` in the evaluation and viewing scripts).
- Some files have CRLF line endings on purpose (`git ls-files --eol | grep i/crlf`). Edit them without converting.
- When moving files, add `old new` lines to `archive/moved_<date>.txt`, then mirror the moves on Hugging Face with
  `python scripts/sync/hf_sync.py --move archive/moved_<date>.txt` (a dry run; add `--apply`).

## Hugging Face mirror (`abzhong/nero-catch`, private)

- It holds everything git leaves out: all checkpoints, `models/third_party/` (AgileX URDF), videos, `runs/catch_records/`,
  `design/legacy/gen/`. Download pieces with `hf download abzhong/nero-catch --local-dir . --include "<pattern>"`.
- `python scripts/sync/hf_sync.py` uploads the working tree; it never deletes on the Hub. GitHub Actions also syncs on push.
- `.env` holds the Hugging Face token. Never commit or upload it.
