#!/bin/bash
# Create the project's Python environments inside the repo (WSL2 Ubuntu 24.04, Python 3.12):
#   bash env/setup.sh        -> .venv      training, simulation, rendering, design search (exact versions)
#   bash env/setup.sh cad    -> .venv-cad  CadQuery, only for exporting legacy hood designs to STEP
#   bash env/setup.sh legacy -> .venv plus torch + Stable-Baselines3 for the old CPU trainer (catch/legacy/, ~6 GB)
# Needs these system packages once: sudo apt install -y python3-venv python3-pip libegl1 libgl1-mesa-dri
# The GPU driver comes from Windows: install no NVIDIA driver inside WSL. CUDA comes with the pip packages.
set -e
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}"   # project root (override with NERO_ROOT)
cd "$ROOT"
VENV=.venv; REQ="-r requirements.txt"
if [ "$1" = cad ]; then VENV=.venv-cad; REQ="-r env/requirements-cad.txt"; fi
if [ "$1" = legacy ]; then REQ="-r requirements.txt -r env/requirements-legacy.txt"; fi
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/pip" install $REQ
echo "done: source $VENV/bin/activate"
