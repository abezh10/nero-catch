# env/

| File | What |
|---|---|
| `setup.sh` | Makes `.venv/` in the repo from the root `requirements.txt` (WSL). `setup.sh cad` makes `.venv-cad/` (CadQuery), `setup.sh legacy` adds torch + Stable-Baselines3, `setup.sh blenderproc` makes `.venv-blenderproc/` with Blender and CC0 Poly Haven assets for camera-data rendering (`scripts/cameras/`) |
| `setup_windows.ps1` | Windows Python 3.12 and a venv in `%LOCALAPPDATA%\nero-catch\venv` for the rig tools (`rig/`) |
| `requirements-cad.txt`, `requirements-legacy.txt`, `requirements-windows.txt` | Package lists for those optional environments (the main list is `requirements.txt` at the root) |
| `system.txt` | The machines used: the desktop that produced the results so far, and the current laptop |
